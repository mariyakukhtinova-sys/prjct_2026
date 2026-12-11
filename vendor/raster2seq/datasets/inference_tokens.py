from enum import Enum

class TokenType(Enum):
    """0 for <coord>, 1 for <sep>, 2 for <eos>, 3 for <cls>"""
    coord = 0
    sep = 1
    eos = 2
    cls = 3
