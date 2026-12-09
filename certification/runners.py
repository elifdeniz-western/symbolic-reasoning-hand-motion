"""Run the selected proof search and check its complete-domain coverage."""
from . import refined, extensions, focused
from .input_validation import guard, validate_rom_input, validate_task
from .rom_checker import check_certificate
from .extension_checker import check_tree


def certify_rom(inputs, max_nodes=31, bits=80):
    guard(max_nodes, bits)
    validate_rom_input(inputs)
    result = refined.evaluate(inputs, max_nodes=max_nodes, bits=bits)
    coverage = check_certificate(inputs, result) if result['status']=='CERTIFIED' else None
    return result, coverage


def certify_extension(task, max_nodes=31, bits=80, strategy='balanced'):
    guard(max_nodes, bits)
    validate_task(task)
    if strategy not in ('balanced','focused'):
        raise ValueError('Unknown subdivision strategy')
    engine = focused if strategy == 'focused' else extensions
    result = engine.evaluate(task, max_nodes, bits)
    coverage = check_tree(task, result)
    return result, coverage
