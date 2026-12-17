"""Joint next-swing intelligence (Week 13)."""

__all__ = ["JointSwingPredictor"]


def __getattr__(name: str):
    if name == "JointSwingPredictor":
        from ml.joint_swing.predictor import JointSwingPredictor

        return JointSwingPredictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")