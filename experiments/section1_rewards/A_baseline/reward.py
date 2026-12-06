"""方案 A：到平台的进度、低速站稳、失败处罚。"""


def reward(progress, stable, failed, dt, command, velocity, *, heading_improvement=0.0):
    return progress + dt * stable - failed.astype(progress.dtype)
