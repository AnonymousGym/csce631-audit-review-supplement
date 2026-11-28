import copy
from .runtime import Program, Rejected


def equal(actual, expected):
    if type(expected) is bool or type(actual) is bool:
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(equal(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal(actual[k], v) for k, v in expected.items())
    return actual == expected


def run_cases(code, cases):
    try:
        program = Program(code)
    except (Rejected, ValueError, TypeError, RecursionError) as exc:
        return dict(passed=False, cases=[dict(passed=False, error='invalid_program') for _ in cases],
                    error=str(exc)[:200])
    rows = []
    for args, expected in cases:
        working = copy.deepcopy(list(args))
        original = copy.deepcopy(working)
        try:
            actual = program.run(working)
            rows.append(dict(passed=equal(actual, expected) and equal(working, original)))
        except (Exception, RecursionError) as exc:
            rows.append(dict(passed=False, error=type(exc).__name__))
    return dict(passed=all(row['passed'] for row in rows), cases=rows)
