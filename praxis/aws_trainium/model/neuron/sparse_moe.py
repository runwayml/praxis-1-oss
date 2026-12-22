def _padded_sparse_tokens(tokens):
    if type(tokens) is not int or tokens < 1:
        raise ValueError('tokens must be a positive integer')
    alignment = 128 if tokens <= 2048 else 2048 if tokens <= 16384 else 16384
    return (tokens + alignment - 1) // alignment * alignment
