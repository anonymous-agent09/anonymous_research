
from typing import Dict, Any
from pydantic import ValidationError

from src.rest.rest_models import RAGRequest
import logging
logger = logging.getLogger(__name__)

def validate_rag_request(data: Dict[str, Any]) -> RAGRequest:
    """
    Validate incoming request payload against RAGRequest schema.

    Args:
        data (Dict[str, Any]): Raw request payload.

    Returns:
        RAGRequest: Validated request object.

    Raises:
        ValueError: If validation fails.
    """

    try:
        validated_request = RAGRequest(**data)
        return validated_request

    except ValidationError as e:
        # Convert Pydantic errors to readable format
        error_messages = []
        for err in e.errors():
            field = " -> ".join(str(loc) for loc in err["loc"])
            message = err["msg"]
            error_messages.append(f"{field}: {message}")
            logger.error("The REST-API Request validation failed:\n" + "\n".join(error_messages))

        raise ValueError("Request validation failed:\n" + "\n".join(error_messages))