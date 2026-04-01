from fastapi import APIRouter, Depends, HTTPException, Request, status

from rag_api.dependencies import get_current_user
from rag_api.models.db import User
from rag_api.models.memory import MemoryItem, MemoryItemResponse, MemoryListResponse

router = APIRouter()

MEMORY_NAMESPACE_PREFIX = "memory"


def _get_store(request: Request):
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Memory store not available",
        )
    return store


def _ns(user: User) -> tuple[str, str]:
    return (MEMORY_NAMESPACE_PREFIX, str(user.id))


@router.get("/", response_model=MemoryListResponse)
async def list_memories(
    request: Request,
    current_user: User = Depends(get_current_user),
):
    """List all memories for the current user."""
    store = _get_store(request)
    items = await store.asearch(_ns(current_user), limit=100)
    return MemoryListResponse(
        items=[
            MemoryItemResponse(
                key=item.key,
                content=item.value.get("content", ""),
                category=item.value.get("category"),
                created_at=item.created_at.isoformat() if item.created_at else None,
                updated_at=item.updated_at.isoformat() if item.updated_at else None,
            )
            for item in items
        ]
    )


@router.put("/{key}", response_model=MemoryItemResponse, status_code=status.HTTP_200_OK)
async def upsert_memory(
    key: str,
    body: MemoryItem,
    request: Request,
    current_user: User = Depends(get_current_user),
):
    """Create or update a memory for the current user."""
    store = _get_store(request)
    value = {"content": body.content, "category": body.category}
    await store.aput(_ns(current_user), key, value)
    return MemoryItemResponse(key=key, content=body.content, category=body.category)


@router.delete("/{key}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_memory(
    key: str,
    request: Request,
    current_user: User = Depends(get_current_user),
):
    """Delete a specific memory for the current user."""
    store = _get_store(request)
    await store.adelete(_ns(current_user), key)
