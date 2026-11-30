# Copyright 2026 FIZ-Karlsruhe (Mustafa Sofean)

import os
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langfuse import Langfuse
from langfuse.langchain.CallbackHandler import LangchainCallbackHandler


def create_langfuse_handler(langfuse_config: dict):
    os.environ["LANGFUSE_PUBLIC_KEY"] = langfuse_config["public_key"]
    os.environ["LANGFUSE_SECRET_KEY"] = langfuse_config["secret_key"]
    os.environ["LANGFUSE_HOST"] = langfuse_config["host"]
    # initialize client
    langfuse = get_client()
    # create handler
    handler = LangchainCallbackHandler()
    return handler