import logging
import os

from src.core.appconfig import get_config

logger = logging.getLogger("starfarm.database")

# DB Clients
mongo_client = None
db = None
redis_client = None


def _db_name_from_uri(mongo_uri: str) -> str:
    """mongodb://host:port/database_name?opts -> database_name (default 'starfarm')."""
    rest = mongo_uri.split("://", 1)[-1]
    if "/" in rest:
        name = rest.split("/", 1)[1].split("?")[0]
        if name:
            return name
    return "starfarm"


async def init_db():
    global mongo_client, db, redis_client
    cfg = get_config()

    if cfg.storage == "memory":
        # Demo mode: in-process MongoDB and Redis fakes. Nothing is persisted.
        try:
            from mongomock_motor import AsyncMongoMockClient
            from fakeredis import FakeAsyncRedis
        except ImportError as e:  # pragma: no cover - both are core dependencies
            raise RuntimeError("Demo storage needs 'mongomock-motor' and 'fakeredis' (run `uv sync`).") from e
        mongo_client = AsyncMongoMockClient()
        db = mongo_client["starfarm"]
        redis_client = FakeAsyncRedis(decode_responses=True)
        logger.warning("STORAGE = in-memory demo (MongoDB/Redis fakes). Data is lost on restart.")
        return

    from motor.motor_asyncio import AsyncIOMotorClient
    from redis.asyncio import Redis

    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/starfarm")
    logger.info("Connecting to MongoDB at %s", mongo_uri.split("@")[-1])  # never log credentials
    try:
        mongo_client = AsyncIOMotorClient(mongo_uri, serverSelectionTimeoutMS=5000)
        await mongo_client.admin.command("ping")
        db_name = _db_name_from_uri(mongo_uri)
        db = mongo_client[db_name]
        logger.info("MongoDB connected successfully to database: %s", db_name)
    except Exception as e:
        logger.error("Failed to connect to MongoDB: %s", e)
        raise RuntimeError(
            f"Cannot reach MongoDB at {mongo_uri.split('@')[-1]}. Start it with `make services` "
            f"(Docker) or run without Docker using `make demo`.") from e

    redis_host = os.getenv("REDIS_HOST", "localhost")
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    logger.info("Connecting to Redis at %s:%s", redis_host, redis_port)
    try:
        redis_client = Redis(host=redis_host, port=redis_port,
                             password=os.getenv("REDIS_PASSWORD") or None,
                             decode_responses=True)
        await redis_client.ping()
        logger.info("Redis connected successfully.")
    except Exception as e:
        logger.error("Failed to connect to Redis: %s", e)
        raise RuntimeError(
            f"Cannot reach Redis at {redis_host}:{redis_port}. Start it with `make services` "
            f"(Docker) or run without Docker using `make demo`.") from e

    await ensure_indexes()


async def ensure_indexes():
    """Idempotent indexes for the collections the app queries most."""
    try:
        await db.users.create_index("username", unique=True)
        await db.predicates.create_index("name", unique=True)
        await db.spaces_documents.create_index([("created_at", -1)])
        await db.spaces_documents.create_index("author")
    except Exception as e:  # an existing duplicate must not stop the app from starting
        logger.warning("Could not create indexes: %s", e)


async def close_db():
    global mongo_client, redis_client
    if mongo_client:
        mongo_client.close()
        logger.info("MongoDB connection closed.")
    if redis_client:
        try:
            await redis_client.aclose()
        except AttributeError:  # older redis-py
            await redis_client.close()
        logger.info("Redis connection closed.")


def get_db():
    if db is None:
        raise RuntimeError("Database not initialized. Call init_db() first.")
    return db


def get_redis():
    if redis_client is None:
        raise RuntimeError("Redis not initialized. Call init_db() first.")
    return redis_client
