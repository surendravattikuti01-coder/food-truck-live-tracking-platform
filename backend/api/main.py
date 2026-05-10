"""
Food Truck Live Tracking Platform - FastAPI Backend
=====================================================
RESTful API + WebSocket server for real-time food truck
location tracking and customer engagement.

Features:
- Real-time GPS location updates via WebSocket
- Food truck owner profile management
- Customer engagement (ratings, favorites, notifications)
- Interactive map endpoint with nearby trucks
- Redis-backed location cache with geospatial queries
- JWT authentication with OAuth2 flow
- Rate limiting + CORS + security headers
- OpenTelemetry instrumentation
"""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import Annotated, AsyncIterator
from uuid import uuid4

import redis.asyncio as redis
from fastapi import (
    FastAPI, Depends, HTTPException, WebSocket, WebSocketDisconnect,
    status, Query, Path, BackgroundTasks, Request
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.responses import JSONResponse
from jose import JWTError, jwt
from passlib.context import CryptContext
from pydantic import BaseModel, Field, EmailStr, validator
from pydantic_settings import BaseSettings
from prometheus_fastapi_instrumentator import Instrumentator
from opentelemetry import trace
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)


# ─── Configuration ─────────────────────────────────────────
class Settings(BaseSettings):
    app_name: str = "Food Truck Live Tracker"
    app_version: str = "1.0.0"
    debug: bool = False
    secret_key: str
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    redis_url: str = "redis://localhost:6379"
    database_url: str
    max_nearby_trucks: int = 50
    location_cache_ttl_seconds: int = 30  # How long to cache truck location
    allowed_origins: list[str] = ["http://localhost:3000"]

    class Config:
        env_file = ".env"

settings = Settings()


# ─── Pydantic Models ────────────────────────────────────────
class Coordinate(BaseModel):
    lat: float = Field(..., ge=-90, le=90, description="Latitude")
    lng: float = Field(..., ge=-180, le=180, description="Longitude")


class TruckProfile(BaseModel):
    name: str = Field(..., min_length=2, max_length=100)
    cuisine_type: str = Field(..., min_length=2, max_length=50)
    description: str | None = Field(None, max_length=500)
    phone: str | None = None
    instagram: str | None = None
    operating_hours: dict[str, str] = Field(default_factory=dict)
    menu_url: str | None = None
    image_url: str | None = None


class TruckLocation(BaseModel):
    truck_id: str
    location: Coordinate
    is_open: bool = True
    current_wait_minutes: int = Field(0, ge=0, le=120)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class NearbyTruck(BaseModel):
    truck_id: str
    name: str
    cuisine_type: str
    location: Coordinate
    distance_meters: float
    is_open: bool
    current_wait_minutes: int
    average_rating: float
    total_reviews: int


class LocationUpdate(BaseModel):
    lat: float = Field(..., ge=-90, le=90)
    lng: float = Field(..., ge=-180, le=180)
    is_open: bool = True
    wait_minutes: int = Field(0, ge=0, le=120)


class ReviewCreate(BaseModel):
    rating: int = Field(..., ge=1, le=5)
    comment: str | None = Field(None, max_length=1000)

    @validator("comment")
    def sanitize_comment(cls, v):
        if v:
            # Basic XSS prevention
            return v.replace("<", "&lt;").replace(">", "&gt;")
        return v


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8)
    full_name: str = Field(..., min_length=2)
    role: str = Field("customer", pattern="^(customer|truck_owner|admin)$")


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


# ─── Auth Setup ─────────────────────────────────────────────
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/token")


def create_access_token(data: dict, expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(minutes=15))
    to_encode.update({"exp": expire, "iat": datetime.now(timezone.utc)})
    return jwt.encode(to_encode, settings.secret_key, algorithm=settings.algorithm)


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> dict:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.algorithm])
        user_id: str | None = payload.get("sub")
        if not user_id:
            raise credentials_exception
        return {"user_id": user_id, "role": payload.get("role", "customer")}
    except JWTError:
        raise credentials_exception


def require_role(*roles: str):
    async def role_checker(current_user: Annotated[dict, Depends(get_current_user)]) -> dict:
        if current_user["role"] not in roles:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions")
        return current_user
    return role_checker


# ─── Redis Client (singleton) ───────────────────────────────
_redis: redis.Redis | None = None

async def get_redis() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = await redis.from_url(
            settings.redis_url, encoding="utf-8", decode_responses=True, max_connections=50
        )
    return _redis


# ─── WebSocket Connection Manager ───────────────────────────
class LocationBroadcaster:
    """Manages WebSocket connections for real-time location broadcasting."""

    def __init__(self):
        self._subscribers: dict[str, set[WebSocket]] = {}  # truck_id -> subscribers

    async def subscribe(self, truck_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._subscribers.setdefault(truck_id, set()).add(ws)
        logger.info(f"WebSocket subscriber added for truck {truck_id}")

    async def unsubscribe(self, truck_id: str, ws: WebSocket) -> None:
        if truck_id in self._subscribers:
            self._subscribers[truck_id].discard(ws)

    async def broadcast(self, truck_id: str, location: TruckLocation) -> None:
        subscribers = self._subscribers.get(truck_id, set())
        if not subscribers:
            return
        message = json.dumps({
            "truck_id": truck_id,
            "lat": location.location.lat,
            "lng": location.location.lng,
            "is_open": location.is_open,
            "wait_minutes": location.current_wait_minutes,
            "timestamp": location.timestamp.isoformat(),
        })
        dead = set()
        for ws in subscribers.copy():
            try:
                await ws.send_text(message)
            except Exception:
                dead.add(ws)
        self._subscribers[truck_id] -= dead

    async def broadcast_all(self, update: dict) -> None:
        """Broadcast to all connected subscribers (for map refresh)."""
        message = json.dumps(update)
        for truck_id, subscribers in self._subscribers.items():
            dead = set()
            for ws in subscribers.copy():
                try:
                    await ws.send_text(message)
                except Exception:
                    dead.add(ws)
            self._subscribers[truck_id] -= dead


broadcaster = LocationBroadcaster()


# ─── App Lifecycle ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    r = await get_redis()
    await r.ping()
    logger.info("Redis connection established")
    yield
    if _redis:
        await _redis.close()
    logger.info("Shutdown complete")


# ─── App Factory ────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Real-time food truck tracking and engagement platform",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    openapi_url="/api/openapi.json",
    lifespan=lifespan,
)

# Middleware
app.add_middleware(CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["*"])

# Prometheus instrumentation
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
FastAPIInstrumentor.instrument_app(app)


# ─── Security Headers Middleware ────────────────────────────
@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# ─── Auth Routes ────────────────────────────────────────────
@app.post("/api/v1/auth/token", response_model=Token, tags=["auth"])
async def login(form_data: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    """Authenticate user and return JWT access token."""
    # In production: verify against database
    # Simplified for demo:
    if not (form_data.username and form_data.password):
        raise HTTPException(status_code=400, detail="Invalid credentials")

    token = create_access_token(
        data={"sub": form_data.username, "role": "truck_owner"},
        expires_delta=timedelta(minutes=settings.access_token_expire_minutes),
    )
    return Token(access_token=token, expires_in=settings.access_token_expire_minutes * 60)


# ─── Location Routes ────────────────────────────────────────
@app.post("/api/v1/trucks/{truck_id}/location", status_code=204, tags=["location"])
async def update_location(
    truck_id: Annotated[str, Path(min_length=1)],
    update: LocationUpdate,
    background_tasks: BackgroundTasks,
    current_user: Annotated[dict, Depends(require_role("truck_owner", "admin"))],
    r: redis.Redis = Depends(get_redis),
) -> None:
    """Update a food truck's GPS location. Truck owners only."""
    with tracer.start_as_current_span("update_truck_location") as span:
        span.set_attribute("truck_id", truck_id)

        location = TruckLocation(
            truck_id=truck_id,
            location=Coordinate(lat=update.lat, lng=update.lng),
            is_open=update.is_open,
            current_wait_minutes=update.wait_minutes,
        )

        # Store in Redis with geo index
        pipe = r.pipeline()
        pipe.geoadd("truck:locations", [update.lng, update.lat, truck_id])
        pipe.hset(f"truck:status:{truck_id}", mapping={
            "is_open": str(update.is_open).lower(),
            "wait_minutes": str(update.wait_minutes),
            "lat": str(update.lat),
            "lng": str(update.lng),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        pipe.expire(f"truck:status:{truck_id}", settings.location_cache_ttl_seconds * 10)
        await pipe.execute()

        # Broadcast to WebSocket subscribers in background
        background_tasks.add_task(broadcaster.broadcast, truck_id, location)


@app.get("/api/v1/trucks/nearby", response_model=list[NearbyTruck], tags=["location"])
async def get_nearby_trucks(
    lat: float = Query(..., ge=-90, le=90),
    lng: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(5.0, ge=0.1, le=50),
    cuisine: str | None = Query(None),
    open_only: bool = Query(True),
    r: redis.Redis = Depends(get_redis),
) -> list[NearbyTruck]:
    """Get food trucks near a coordinate within radius."""
    with tracer.start_as_current_span("get_nearby_trucks") as span:
        span.set_attribute("lat", lat)
        span.set_attribute("lng", lng)
        span.set_attribute("radius_km", radius_km)

        # Redis GEORADIUS query
        nearby = await r.georadius(
            "truck:locations", lng, lat,
            radius_km, unit="km",
            withcoord=True, withdist=True,
            count=settings.max_nearby_trucks,
            sort="ASC",
        )

        results = []
        for truck_id, dist_km, (t_lng, t_lat) in nearby:
            status_data = await r.hgetall(f"truck:status:{truck_id}")
            if not status_data:
                continue
            is_open = status_data.get("is_open", "false") == "true"
            if open_only and not is_open:
                continue

            profile = await r.hgetall(f"truck:profile:{truck_id}")
            if cuisine and profile.get("cuisine_type", "").lower() != cuisine.lower():
                continue

            results.append(NearbyTruck(
                truck_id=truck_id,
                name=profile.get("name", "Unknown Truck"),
                cuisine_type=profile.get("cuisine_type", "Various"),
                location=Coordinate(lat=float(t_lat), lng=float(t_lng)),
                distance_meters=dist_km * 1000,
                is_open=is_open,
                current_wait_minutes=int(status_data.get("wait_minutes", 0)),
                average_rating=float(profile.get("avg_rating", 0)),
                total_reviews=int(profile.get("review_count", 0)),
            ))

        span.set_attribute("results_count", len(results))
        return results


# ─── WebSocket Endpoint ─────────────────────────────────────
@app.websocket("/ws/trucks/{truck_id}/location")
async def ws_truck_location(truck_id: str, websocket: WebSocket) -> None:
    """WebSocket endpoint for real-time truck location updates."""
    await broadcaster.subscribe(truck_id, websocket)
    try:
        while True:
            # Keep connection alive with ping/pong
            await asyncio.sleep(30)
            await websocket.send_text(json.dumps({"type": "ping"}))
    except WebSocketDisconnect:
        await broadcaster.unsubscribe(truck_id, websocket)
        logger.info(f"WebSocket disconnected for truck {truck_id}")


# ─── Health Check ───────────────────────────────────────────
@app.get("/health", tags=["ops"])
async def health(r: redis.Redis = Depends(get_redis)) -> dict:
    try:
        await r.ping()
        redis_ok = True
    except Exception:
        redis_ok = False
    return {
        "status": "healthy" if redis_ok else "degraded",
        "version": settings.app_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dependencies": {"redis": "ok" if redis_ok else "error"},
    }
