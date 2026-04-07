class WiseError(RuntimeError):
    pass


class UnsupportedOpError(WiseError):
    pass


class BackendNotImplementedError(WiseError):
    pass
