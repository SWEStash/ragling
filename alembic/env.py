from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool

from alembic import context

# Alembic Config object
config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# -- Our models --
from rag_api.models.db import Base  # noqa: E402  (must come after sys.path setup)

target_metadata = Base.metadata

# Inject DATABASE_URI from settings so alembic doesn't need a hardcoded URL.
# Run migrations with:  alembic upgrade head
from rag_api.config import get_settings  # noqa: E402

config.set_main_option("sqlalchemy.url", get_settings().DATABASE_URI)


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a live connection (useful for review/audit)."""
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        # Exclude tables managed by langchain_postgres and langgraph
        include_schemas=False,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live database connection."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
