"""Shared telemetry and analysis schema using Python stdlib only."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union


PathLike = Union[str, Path]


@dataclass
class CourtCalibration:
    """First-frame court geometry, homography, and static hoop calibration."""

    image_width: int
    image_height: int
    court_points_px: list[list[float]]
    court_points_m: list[list[float]]
    homography: list[list[float]]
    rim_bbox: list[float]
    backboard_bbox: list[float]
    rim_court_xy: list[float]
    court_polygon_px: list[list[float]]
    camera_angle: str = "center"  # "left" | "center" | "right"

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "court_points_px": [[float(v) for v in pt] for pt in self.court_points_px],
            "court_points_m": [[float(v) for v in pt] for pt in self.court_points_m],
            "homography": [[float(v) for v in row] for row in self.homography],
            "rim_bbox": [float(v) for v in self.rim_bbox],
            "backboard_bbox": [float(v) for v in self.backboard_bbox],
            "rim_court_xy": [float(v) for v in self.rim_court_xy],
            "court_polygon_px": [[float(v) for v in pt] for pt in self.court_polygon_px],
            "camera_angle": str(self.camera_angle),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CourtCalibration":
        return cls(
            image_width=int(data["image_width"]),
            image_height=int(data["image_height"]),
            court_points_px=[[float(v) for v in pt] for pt in data["court_points_px"]],
            court_points_m=[[float(v) for v in pt] for pt in data["court_points_m"]],
            homography=[[float(v) for v in row] for row in data["homography"]],
            rim_bbox=[float(v) for v in data["rim_bbox"]],
            backboard_bbox=[float(v) for v in data["backboard_bbox"]],
            rim_court_xy=[float(v) for v in data["rim_court_xy"]],
            court_polygon_px=[[float(v) for v in pt] for pt in data["court_polygon_px"]],
            camera_angle=str(data.get("camera_angle", "center")),
        )


@dataclass
class PlayerInfo:
    """Persistent player identity across the video session."""

    id: str
    name: str
    color: str
    avatar_path: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "name": str(self.name),
            "color": str(self.color),
            "avatar_path": None if self.avatar_path is None else str(self.avatar_path),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlayerInfo":
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            color=str(data["color"]),
            avatar_path=data.get("avatar_path"),
        )


@dataclass
class GameSegment:
    """A single continuous pickup game segment within the video."""

    game_id: str
    index: int
    start_sec: float
    end_sec: float
    roster: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "game_id": str(self.game_id),
            "index": int(self.index),
            "start_sec": float(self.start_sec),
            "end_sec": float(self.end_sec),
            "roster": [str(pid) for pid in self.roster],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameSegment":
        return cls(
            game_id=str(data["game_id"]),
            index=int(data["index"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            roster=[str(pid) for pid in data.get("roster", [])],
        )


@dataclass
class GameEvent:
    """A detected basketball event (SCORE, MISS, REBOUND, ASSIST, PASS, etc.)."""

    id: str
    game_id: str
    t: float
    type: str
    player_id: str
    points: int = 0
    shot_xy: Optional[list[float]] = None
    linked_event_id: Optional[str] = None
    confidence: float = 1.0
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "game_id": str(self.game_id),
            "t": float(self.t),
            "type": str(self.type),
            "player_id": str(self.player_id),
            "points": int(self.points),
            "shot_xy": None if self.shot_xy is None else [float(v) for v in self.shot_xy],
            "linked_event_id": (
                None if self.linked_event_id is None else str(self.linked_event_id)
            ),
            "confidence": float(self.confidence),
            "description": str(self.description),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameEvent":
        shot_xy = data.get("shot_xy")
        return cls(
            id=str(data["id"]),
            game_id=str(data["game_id"]),
            t=float(data["t"]),
            type=str(data["type"]),
            player_id=str(data["player_id"]),
            points=int(data.get("points", 0)),
            shot_xy=None if shot_xy is None else [float(v) for v in shot_xy],
            linked_event_id=data.get("linked_event_id"),
            confidence=float(data.get("confidence", 1.0)),
            description=str(data.get("description", "")),
        )


@dataclass
class FramePlayerState:
    """Player court position (0..1 normalized) and normalized video bbox [x1, y1, x2, y2]."""

    id: str
    x: float
    y: float
    bbox: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "x": float(self.x),
            "y": float(self.y),
            "bbox": [float(v) for v in self.bbox],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FramePlayerState":
        return cls(
            id=str(data["id"]),
            x=float(data["x"]),
            y=float(data["y"]),
            bbox=[float(v) for v in data["bbox"]],
        )


@dataclass
class FrameBallState:
    """Ball court position (0..1), normalized height h, motion state, and optional owner/bbox."""

    x: float
    y: float
    h: float
    state: str
    owner: Optional[str] = None
    bbox: Optional[list[float]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "h": float(self.h),
            "state": str(self.state),
            "owner": None if self.owner is None else str(self.owner),
            "bbox": None if self.bbox is None else [float(v) for v in self.bbox],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameBallState":
        bbox = data.get("bbox")
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            h=float(data["h"]),
            state=str(data["state"]),
            owner=data.get("owner"),
            bbox=None if bbox is None else [float(v) for v in bbox],
        )


@dataclass
class TelemetryFrame:
    """Single telemetry timestamp snapshot of ball and active players."""

    t: float
    game_id: str
    ball: Optional[FrameBallState]
    players: list[FramePlayerState]

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": float(self.t),
            "game_id": str(self.game_id),
            "ball": None if self.ball is None else self.ball.to_dict(),
            "players": [p.to_dict() for p in self.players],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TelemetryFrame":
        ball_data = data.get("ball")
        return cls(
            t=float(data["t"]),
            game_id=str(data["game_id"]),
            ball=None if ball_data is None else FrameBallState.from_dict(ball_data),
            players=[FramePlayerState.from_dict(p) for p in data.get("players", [])],
        )


@dataclass
class PlayerStats:
    """Aggregated player box-score statistics."""

    player_id: str
    points: int = 0
    rebounds: int = 0
    assists: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": str(self.player_id),
            "points": int(self.points),
            "rebounds": int(self.rebounds),
            "assists": int(self.assists),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PlayerStats":
        return cls(
            player_id=str(data["player_id"]),
            points=int(data.get("points", 0)),
            rebounds=int(data.get("rebounds", 0)),
            assists=int(data.get("assists", 0)),
        )


@dataclass
class ProjectMeta:
    """Video and analysis metadata."""

    video_path: str
    fps: float
    telemetry_hz: float
    duration_sec: float
    scoring_rule: str = "1_2_pickup"
    court_size_m: list[float] = field(default_factory=lambda: [15.0, 14.0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": str(self.video_path),
            "fps": float(self.fps),
            "telemetry_hz": float(self.telemetry_hz),
            "duration_sec": float(self.duration_sec),
            "scoring_rule": str(self.scoring_rule),
            "court_size_m": [float(v) for v in self.court_size_m],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProjectMeta":
        return cls(
            video_path=str(data["video_path"]),
            fps=float(data["fps"]),
            telemetry_hz=float(data["telemetry_hz"]),
            duration_sec=float(data["duration_sec"]),
            scoring_rule=str(data.get("scoring_rule", "1_2_pickup")),
            court_size_m=[float(v) for v in data.get("court_size_m", [15.0, 14.0])],
        )


@dataclass
class AnalysisResult:
    """Complete serialized output of the basketball analysis pipeline."""

    meta: ProjectMeta
    calibration: CourtCalibration
    players: list[PlayerInfo] = field(default_factory=list)
    games: list[GameSegment] = field(default_factory=list)
    events: list[GameEvent] = field(default_factory=list)
    frames: list[TelemetryFrame] = field(default_factory=list)
    game_stats: dict[str, dict[str, PlayerStats]] = field(default_factory=dict)
    total_stats: dict[str, PlayerStats] = field(default_factory=dict)
    version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": str(self.version),
            "meta": self.meta.to_dict(),
            "calibration": self.calibration.to_dict(),
            "players": [p.to_dict() for p in self.players],
            "games": [g.to_dict() for g in self.games],
            "events": [e.to_dict() for e in self.events],
            "frames": [f.to_dict() for f in self.frames],
            "game_stats": {
                str(game_id): {
                    str(pid): stats.to_dict() for pid, stats in roster_stats.items()
                }
                for game_id, roster_stats in self.game_stats.items()
            },
            "total_stats": {
                str(pid): stats.to_dict() for pid, stats in self.total_stats.items()
            },
        }

    def to_json(self, path: PathLike) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AnalysisResult":
        raw_game_stats = d.get("game_stats", {})
        game_stats: dict[str, dict[str, PlayerStats]] = {
            str(game_id): {
                str(pid): PlayerStats.from_dict(stats_dict)
                for pid, stats_dict in roster_stats.items()
            }
            for game_id, roster_stats in raw_game_stats.items()
        }
        raw_total_stats = d.get("total_stats", {})
        total_stats: dict[str, PlayerStats] = {
            str(pid): PlayerStats.from_dict(stats_dict)
            for pid, stats_dict in raw_total_stats.items()
        }
        return cls(
            version=str(d.get("version", "1.0")),
            meta=ProjectMeta.from_dict(d["meta"]),
            calibration=CourtCalibration.from_dict(d["calibration"]),
            players=[PlayerInfo.from_dict(p) for p in d.get("players", [])],
            games=[GameSegment.from_dict(g) for g in d.get("games", [])],
            events=[GameEvent.from_dict(e) for e in d.get("events", [])],
            frames=[TelemetryFrame.from_dict(f) for f in d.get("frames", [])],
            game_stats=game_stats,
            total_stats=total_stats,
        )

    @classmethod
    def from_json(cls, path: PathLike) -> "AnalysisResult":
        in_path = Path(path)
        with in_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_dict(data)
