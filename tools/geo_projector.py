#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Self-contained monocular pinhole + 6-DoF attitude ray-cast GeoProjector
and 3D camera-frustum visibility test (Eq. 3 and Eq. 7 of pipeline_b_concept.tex).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import numpy as np

EARTH_RADIUS_M: float = 6371000.0
GEOMETRY_COS_LAT_EPS: float = 1e-6
GEOMETRY_EPS: float = 1e-12
GEOMETRY_UNIT_EPS: float = 1e-12
GEOMETRY_MIN_AGL_M: float = 0.5
GEOMETRY_MIN_VFOV_DEG: float = 0.01
GEOMETRY_MAX_VFOV_DEG: float = 179.0


class GeoProjector:
    """Project 2D pixels to a ground-plane or structural-contact GPS point (lat/lon)
    using pinhole camera intrinsics + full 6-DoF UAV attitude (roll, pitch, yaw)
    and calibrated 3-DoF camera mount rotation (mount_roll, mount_pitch, mount_yaw).
    Also provides the exact 3D camera-frame frustum test of Eq. (3).
    """

    @staticmethod
    def _rot_x(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)

    @staticmethod
    def _rot_y(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)

    @staticmethod
    def _rot_z(deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)

    @staticmethod
    def _ned_from_body(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
        # Body (x forward, y right, z down) -> NED (x north, y east, z down)
        return GeoProjector._rot_z(yaw_deg) @ GeoProjector._rot_y(pitch_deg) @ GeoProjector._rot_x(roll_deg)

    @staticmethod
    def frustum_visibility_3d(
        uav_lat: float,
        uav_lon: float,
        uav_alt_agl: float,
        uav_yaw_deg: float,
        uav_pitch_deg: float,
        uav_roll_deg: float,
        obs_lat: float,
        obs_lon: float,
        obs_h_m: float,
        *,
        mount_yaw_deg: float = 24.0,
        mount_pitch_deg: float = -31.0,
        mount_roll_deg: float = 0.0,
        vfov_deg: float = 77.0,
        aspect: float = 2160.0 / 3840.0,
        d_min_m: float = 18.0,
        d_max_m: float = 215.0,
        margin_deg: float = 4.0,
    ) -> Tuple[bool, str]:
        """Exact 6-DoF 3D camera-frame frustum test matching Eq. (3) in the manuscript:
            p_i^cam(t) = R_align^T R_mount^T R_body^T(phi, theta, psi) (p_i^NED - p_u^NED(t))
            FoV_i(t) = I(d_i in [d_min, d_max] and z_cam > 0
                         and |x_cam / z_cam| <= tan(psi_h_eff / 2)
                         and |y_cam / z_cam| <= tan(psi_v_eff / 2))
        where psi_h_eff = psi_h + 2*margin_deg and psi_v_eff = psi_v + 2*margin_deg
        account for attitude/position jitter at the frustum boundary.
        """
        dn = math.radians(obs_lat - uav_lat) * EARTH_RADIUS_M
        de = math.radians(obs_lon - uav_lon) * EARTH_RADIUS_M * math.cos(math.radians(uav_lat))
        dd = float(uav_alt_agl - obs_h_m)  # NED: down is positive
        slant_3d = math.sqrt(dn * dn + de * de + dd * dd)
        range_h = math.hypot(dn, de)

        # Transform NED relative vector [dn, de, dd] -> Body -> Mount -> Optical Camera frame [x_right, y_down, z_fwd]
        p_ned = np.array([dn, de, dd], dtype=float)
        R_ned_body = GeoProjector._ned_from_body(float(uav_yaw_deg), float(uav_pitch_deg), float(uav_roll_deg))
        R_mount = (
            GeoProjector._rot_z(float(mount_yaw_deg))
            @ GeoProjector._rot_y(float(mount_pitch_deg))
            @ GeoProjector._rot_x(float(mount_roll_deg))
        )
        R_body_cam_align = np.array(
            [
                [0.0, 0.0, 1.0],  # body_x = cam_z (forward)
                [1.0, 0.0, 0.0],  # body_y = cam_x (right)
                [0.0, 1.0, 0.0],  # body_z = cam_y (down)
            ],
            dtype=float,
        )
        p_cam = R_body_cam_align.T @ (R_mount.T @ (R_ned_body.T @ p_ned))
        x_cam, y_cam, z_cam = float(p_cam[0]), float(p_cam[1]), float(p_cam[2])

        if z_cam <= 0.1 or slant_3d < d_min_m or slant_3d > d_max_m:
            return False, f"d={slant_3d:.0f}m;z={z_cam:.1f}m;out_range"

        vfov_rad = math.radians(float(vfov_deg))
        hfov_deg = math.degrees(2.0 * math.atan(math.tan(vfov_rad / 2.0) * float(aspect)))
        tan_h = math.tan(math.radians(hfov_deg / 2.0 + float(margin_deg)))
        tan_v = math.tan(math.radians(float(vfov_deg) / 2.0 + float(margin_deg)))

        az_ratio = abs(x_cam / z_cam)
        el_ratio = abs(y_cam / z_cam)
        vis = bool((az_ratio <= tan_h) and (el_ratio <= tan_v))
        basis = (
            f"d={slant_3d:.0f}/{d_max_m:.0f};"
            f"az={math.degrees(math.atan(az_ratio)):.0f}/{hfov_deg/2+margin_deg:.0f};"
            f"el={math.degrees(math.atan(el_ratio)):.0f}/{vfov_deg/2+margin_deg:.0f}"
        )
        return vis, basis

    @staticmethod
    def _offset_latlon(drone_lat: float, drone_lon: float, north_m: float, east_m: float) -> Tuple[float, float]:
        R = float(EARTH_RADIUS_M)
        lat_rad = math.radians(float(drone_lat))
        dlat = float(north_m) / R
        cos_lat = float(math.cos(lat_rad)) if math.isfinite(float(math.cos(lat_rad))) else float(GEOMETRY_COS_LAT_EPS)
        denom = R * (cos_lat if cos_lat > 0 else float(GEOMETRY_COS_LAT_EPS))
        dlon = float(east_m) / denom
        return float(drone_lat) + math.degrees(dlat), float(drone_lon) + math.degrees(dlon)

    @staticmethod
    def pixel_to_ground_offset_m(
        px_y: float,
        px_x: float,
        *,
        image_height: int,
        image_width: int,
        drone_yaw_deg: float,
        drone_pitch_deg: float,
        drone_roll_deg: float,
        alt_agl_m: float,
        camera_vfov_deg: float,
        mount_roll_deg: float,
        mount_pitch_deg: float,
        mount_yaw_deg: float,
        max_range_m: float,
        clamp_to_max_range: bool = False,
        max_range_margin_m: float = 0.0,
    ) -> Optional[dict]:
        h = float(alt_agl_m)
        if not math.isfinite(h) or h < float(GEOMETRY_MIN_AGL_M):
            return None

        ray_ned = GeoProjector.pixel_to_ray_ned(
            px_y,
            px_x,
            image_height=image_height,
            image_width=image_width,
            drone_yaw_deg=drone_yaw_deg,
            drone_pitch_deg=drone_pitch_deg,
            drone_roll_deg=drone_roll_deg,
            camera_vfov_deg=camera_vfov_deg,
            mount_roll_deg=mount_roll_deg,
            mount_pitch_deg=mount_pitch_deg,
            mount_yaw_deg=mount_yaw_deg,
        )
        if ray_ned is None:
            return None

        down = float(ray_ned[2])
        if not math.isfinite(down) or down <= float(GEOMETRY_COS_LAT_EPS):
            return None

        t = h / down
        if not math.isfinite(t) or t <= 0.0:
            return None

        north_m = float(ray_ned[0]) * t
        east_m = float(ray_ned[1]) * t
        dist_h = math.hypot(north_m, east_m)
        if not math.isfinite(dist_h):
            return None

        max_r = float(max_range_m)
        margin_m = max(0.0, float(max_range_margin_m))
        clamped = False
        if math.isfinite(max_r) and max_r > 0.0 and dist_h > (max_r + margin_m):
            if not bool(clamp_to_max_range):
                return None
            scale = max_r / (dist_h + float(GEOMETRY_EPS))
            north_m *= scale
            east_m *= scale
            dist_h = max_r
            clamped = True

        slant_3d_m = math.sqrt(north_m * north_m + east_m * east_m + h * h)
        return {
            "north_m": float(north_m),
            "east_m": float(east_m),
            "distance_m": float(dist_h),
            "horiz_range_m": float(dist_h),
            "slant_3d_m": float(slant_3d_m),
            "ray_down": float(down),
            "range_clamped": bool(clamped),
        }

    @staticmethod
    def pixel_to_ray_ned(
        px_y: float,
        px_x: float,
        *,
        image_height: int,
        image_width: int,
        drone_yaw_deg: float,
        drone_pitch_deg: float,
        drone_roll_deg: float,
        camera_vfov_deg: float,
        mount_roll_deg: float,
        mount_pitch_deg: float,
        mount_yaw_deg: float,
    ) -> Optional[np.ndarray]:
        if image_height <= 0 or image_width <= 0:
            return None

        u = float(max(0.0, min(float(image_width - 1), float(px_x))))
        v = float(max(0.0, min(float(image_height - 1), float(px_y))))

        vfov_rad = math.radians(float(camera_vfov_deg))
        if not (0.01 < vfov_rad < math.radians(179.0)):
            return None

        H = float(image_height)
        W = float(image_width)
        fy = (H / 2.0) / math.tan(vfov_rad / 2.0)
        hfov_rad = 2.0 * math.atan(math.tan(vfov_rad / 2.0) * (W / H))
        fx = (W / 2.0) / math.tan(hfov_rad / 2.0)
        cx = W / 2.0
        cy = H / 2.0

        x_cam = (u - cx) / fx
        y_cam = (v - cy) / fy
        z_cam = 1.0
        ray_cam = np.array([x_cam, y_cam, z_cam], dtype=float)
        ray_cam = ray_cam / (np.linalg.norm(ray_cam) + float(GEOMETRY_UNIT_EPS))

        R_body_cam_align = np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=float,
        )

        R_mount = (
            GeoProjector._rot_z(mount_yaw_deg)
            @ GeoProjector._rot_y(mount_pitch_deg)
            @ GeoProjector._rot_x(mount_roll_deg)
        )
        ray_body = R_mount @ (R_body_cam_align @ ray_cam)

        R_ned_body = GeoProjector._ned_from_body(float(drone_yaw_deg), float(drone_pitch_deg), float(drone_roll_deg))
        ray_ned = R_ned_body @ ray_body
        ray_ned = ray_ned / (np.linalg.norm(ray_ned) + float(GEOMETRY_UNIT_EPS))
        return ray_ned
