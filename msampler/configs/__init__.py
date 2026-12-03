"""Configuration modules."""
from .base import (
    TrainConfig,
    SystemConfig,
    TeacherConfig,
    StudentConfig,
    RWTBConfig,
    DataConfig,
)
from .dw4 import DW4SystemConfig, DW4TeacherConfig, DW4StudentConfig, get_dw4_config
from .adp import ADPSystemConfig, ADPTeacherConfig, get_adp_config

__all__ = [
    # Base configs
    'TrainConfig',
    'SystemConfig',
    'TeacherConfig',
    'StudentConfig',
    'RWTBConfig',
    'DataConfig',
    # DW4
    'DW4SystemConfig',
    'DW4TeacherConfig',
    'DW4StudentConfig',
    'get_dw4_config',
    # ADP
    'ADPSystemConfig',
    'ADPTeacherConfig',
    'get_adp_config',
]
