"""Errors raised while building features."""

from data.errors import DataError


class FeatureError(DataError):
    """The candle frame does not satisfy the feature-spec contract."""
