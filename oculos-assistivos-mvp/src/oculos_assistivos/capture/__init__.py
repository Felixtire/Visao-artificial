"""Camada de captura de vídeo e controle de permissão de câmera."""

from .permission import request_camera_permission, require_camera_permission

__all__ = ["request_camera_permission", "require_camera_permission"]
