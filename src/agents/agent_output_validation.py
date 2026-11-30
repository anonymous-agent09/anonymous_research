# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

from typing import Type, TypeVar, Optional
from pydantic import BaseModel, ValidationError
import logging

T = TypeVar("T", bound=BaseModel)

def validate_llm_output(
    llm_output: dict,
    model: Type[T],
) -> Optional[T]:
    """
    Validate the output format of the agent against a Pydantic model.

    :param llm_output: Raw LLM output as dict
    :param model: Pydantic model to validate against
    :return: Validated model instance or None
    """
    try:
        return model.model_validate(llm_output)
    except ValidationError as e:
        logging.error(
            f"LLM output does not match {model.__name__}: {str(e)}"
        )
        print(
            f"LLM output does not match {model.__name__}: {str(e)}"
        )
        return None
