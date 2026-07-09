class Configuration:
    def __init__(self, precision: str, generalize_symmetry: bool, cache: str):
        assert(precision in {'32', '64'})
        assert(isinstance(generalize_symmetry, bool))
        assert(cache in {'warm', 'cold'})

        self.precision = precision
        self.generalize_symmetry = generalize_symmetry
        self.cache = cache
    
    def get_make_flags(self) -> str:
        return [f"PRECISION={self.precision}", f"GENERALIZE_SYMMETRY={'1' if self.generalize_symmetry else '0'}"]

    def get_ncu_flags(self) -> str:
        return ["--cache-control", 'none' if self.cache == 'warm' else 'all']

    def get_precision_generality_tag(self) -> str:
        return f"{self.precision}_{'1' if self.generalize_symmetry else '0'}"

    def get_precision_generality_cache_tag(self) -> str:
        return f"{self.precision}_{'gen' if self.generalize_symmetry else 'sym'}_{self.cache}"
    
    def get_generality_tag(self) -> str:
        return f"{'gen' if self.generalize_symmetry else 'sym'}"

    def __repr__(self):
        return f"Configuration(precision={repr(self.precision)}, generalize_symmetry={repr(self.generalize_symmetry)}, cache={repr(self.cache)})"
