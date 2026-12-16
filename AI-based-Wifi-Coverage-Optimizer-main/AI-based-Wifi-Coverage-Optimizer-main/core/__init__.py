"""Core layout, geometry, and Wi-Fi rasterization APIs."""
from .layout import (
    BackgroundImage,
    DetectedRoom,
    Layout,
    Opening,
    Point,
    RoomLabel,
    Router,
    Wall,
    WallPiece,
    detect_rooms,
    load_layout,
    point_in_polygon,
    save_layout,
    segment_intersection,
    split_wall_at_openings,
    wall_pieces,
)
from .rasterizer import RasterizedLayout, rasterize_layout, trace_rasterized_loss_db, trace_wall_loss_db

__all__ = [
    "BackgroundImage", "DetectedRoom", "Layout", "Opening", "Point", "RoomLabel", "Router", "Wall", "WallPiece",
    "detect_rooms", "load_layout", "point_in_polygon", "save_layout", "segment_intersection", "split_wall_at_openings",
    "wall_pieces", "RasterizedLayout", "rasterize_layout", "trace_rasterized_loss_db", "trace_wall_loss_db",
]

from .propagation import (
    DoorwayVirtualSource, MultiRouterResult, PropagationResult,
    discover_doorway_virtual_sources, free_space_path_loss_db,
    predict_all_routers, predict_multi_router, predict_router_rssi, predict_rssi_grid,
)

__all__ += [
    "DoorwayVirtualSource", "MultiRouterResult", "PropagationResult",
    "discover_doorway_virtual_sources", "free_space_path_loss_db",
    "predict_all_routers", "predict_multi_router", "predict_router_rssi", "predict_rssi_grid",
]
