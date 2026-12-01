#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""
PersonaAlign
"""
import transformers
import torch

import numpy as np
import typing as t
from random import seed

def set_seed_everywhere_local(random_seed: int):
    """
    Sets the random seed for transformers, random, torch, and numpy
    Args:
        random_seed: the random seed to set
    """
    transformers.set_seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    np.random.seed(random_seed)
    seed(random_seed)

 
def chunker(seq: t.List[t.Any], batch_size: int) -> t.Generator:
    # Returns a generator of the original sequence split into batches of batch_size. 
    return (seq[pos:pos + batch_size] for pos in range(0, len(seq), batch_size))


def check_required_args(args: t.Dict[str, t.Any], required_args: t.List[str], function_name: str) -> None:
    """
    Given a kwargs dictionary, throws an error if any argument in required args is not available.

    :param args: argparse Namespace or kwargs to check if required_args are present in
    :param required_args: a list of argument names that are required in args, if not found, function
        will throw an exception
    :param function_name: name of function calling check_required_args(), will be passed in error message
        if exception is thrown to help with debugging

    :returns: None
    """
    for arg in required_args:
        if arg not in args:
            raise Exception(f"Arguments to {function_name} must include {arg} parameter.")


def join_with_and(items: t.List[str], last_joiner: str = 'and') -> str:
    """Joins list of items with commas, ending in the last_joiner.
    For example: ['apple', 'banana', 'cherry'] --> 'apple, banana, and cherry'
    Args:
        items: list of words 
        last_joiner: last element to join the items on (if there are more than 2 elements)
    Returns:
        comma separated list with last_joiner as the final combining element
    """
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f"{',' if len(items) > 2 else ''} {last_joiner} {items[-1]}"
