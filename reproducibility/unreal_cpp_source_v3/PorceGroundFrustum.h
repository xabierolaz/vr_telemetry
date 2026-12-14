#pragma once

// Ground-side camera-frustum test (Eq. 3 of the Pipeline-B manuscript) and piecewise belief hazard.
//
// Header-only and free of Unreal types on purpose: the same code is compiled into the plugin and into
// a standalone numerical test (vrih_pipeline_b/evidence_20261028/scripts/s51_frustum_cpp_test.cpp) that
// is compared against the Python reference GeoProjector.frustum_visibility_3d
// (vrih_pipeline_b/tools/geo_projector.py). Conventions are copied from that function verbatim:
//   NED world frame (x north, y east, z down); body frame (x forward, y right, z down);
//   R_ned_body = Rz(yaw) Ry(pitch) Rx(roll); R_mount = Rz(mount_yaw) Ry(mount_pitch) Rx(mount_roll);
//   optical camera frame (x right, y down, z forward) with body_x = cam_z, body_y = cam_x, body_z = cam_y;
//   p_cam = R_align^T R_mount^T R_ned_body^T (p_obs^NED - p_uav^NED), flat-earth local tangent offsets
//   with R_earth = 6371000 m; hfov = 2 atan(tan(vfov/2) * aspect); margin added to each half-angle;
//   visible iff z_cam > 0.1 m, d_min <= slant_3d <= d_max, |x/z| <= tan(hfov/2 + margin),
//   |y/z| <= tan(vfov/2 + margin).

#include <cmath>

namespace PorceEpistemic
{
struct FGroundFrustumParams
{
    double MountYawDeg = 24.0;
    double MountPitchDeg = -31.0;
    double MountRollDeg = 0.0;
    double VFovDeg = 77.0;
    double Aspect = 2160.0 / 3840.0;
    double DMinM = 18.0;
    double DMaxM = 215.0;
    double MarginDeg = 4.0;
};

struct FGroundFrustumResult
{
    bool bVisible = false;
    double XCam = 0.0;
    double YCam = 0.0;
    double ZCam = 0.0;
    double Slant3DM = 0.0;
};

namespace Detail
{
constexpr double EarthRadiusM = 6371000.0;
constexpr double Pi = 3.14159265358979323846;

inline double Rad(double Deg)
{
    return Deg * (Pi / 180.0);
}

// Row-major 3x3.
struct FMat3
{
    double M[3][3];
};

inline FMat3 Mul(const FMat3& A, const FMat3& B)
{
    FMat3 R;
    for (int I = 0; I < 3; ++I)
    {
        for (int J = 0; J < 3; ++J)
        {
            R.M[I][J] = A.M[I][0] * B.M[0][J] + A.M[I][1] * B.M[1][J] + A.M[I][2] * B.M[2][J];
        }
    }
    return R;
}

// R^T v
inline void MulTransposed(const FMat3& A, const double V[3], double Out[3])
{
    for (int J = 0; J < 3; ++J)
    {
        Out[J] = A.M[0][J] * V[0] + A.M[1][J] * V[1] + A.M[2][J] * V[2];
    }
}

inline FMat3 RotX(double Deg)
{
    const double C = std::cos(Rad(Deg));
    const double S = std::sin(Rad(Deg));
    return FMat3{{{1.0, 0.0, 0.0}, {0.0, C, -S}, {0.0, S, C}}};
}

inline FMat3 RotY(double Deg)
{
    const double C = std::cos(Rad(Deg));
    const double S = std::sin(Rad(Deg));
    return FMat3{{{C, 0.0, S}, {0.0, 1.0, 0.0}, {-S, 0.0, C}}};
}

inline FMat3 RotZ(double Deg)
{
    const double C = std::cos(Rad(Deg));
    const double S = std::sin(Rad(Deg));
    return FMat3{{{C, -S, 0.0}, {S, C, 0.0}, {0.0, 0.0, 1.0}}};
}
} // namespace Detail

// Mirrors GeoProjector.frustum_visibility_3d(uav_lat, uav_lon, uav_alt_agl, yaw, pitch, roll,
//                                            obs_lat, obs_lon, obs_h_m, mount..., vfov, aspect, d_min, d_max, margin).
inline FGroundFrustumResult GroundFrustumVisibility(
    double UavLatDeg,
    double UavLonDeg,
    double UavAltAglM,
    double UavYawDeg,
    double UavPitchDeg,
    double UavRollDeg,
    double ObsLatDeg,
    double ObsLonDeg,
    double ObsHeightM,
    const FGroundFrustumParams& P
)
{
    using namespace Detail;
    FGroundFrustumResult Out;
    const double Dn = Rad(ObsLatDeg - UavLatDeg) * EarthRadiusM;
    const double De = Rad(ObsLonDeg - UavLonDeg) * EarthRadiusM * std::cos(Rad(UavLatDeg));
    const double Dd = UavAltAglM - ObsHeightM; // NED: down is positive
    Out.Slant3DM = std::sqrt(Dn * Dn + De * De + Dd * Dd);

    const FMat3 RNedBody = Mul(Mul(RotZ(UavYawDeg), RotY(UavPitchDeg)), RotX(UavRollDeg));
    const FMat3 RMount = Mul(Mul(RotZ(P.MountYawDeg), RotY(P.MountPitchDeg)), RotX(P.MountRollDeg));
    const double PNed[3] = {Dn, De, Dd};
    double PBody[3];
    double PMount[3];
    MulTransposed(RNedBody, PNed, PBody);
    MulTransposed(RMount, PBody, PMount);
    // R_align^T: cam_x = body_y, cam_y = body_z, cam_z = body_x
    Out.XCam = PMount[1];
    Out.YCam = PMount[2];
    Out.ZCam = PMount[0];

    if (Out.ZCam <= 0.1 || Out.Slant3DM < P.DMinM || Out.Slant3DM > P.DMaxM)
    {
        Out.bVisible = false;
        return Out;
    }

    const double VFovRad = Rad(P.VFovDeg);
    const double HFovDeg = 2.0 * std::atan(std::tan(VFovRad / 2.0) * P.Aspect) * (180.0 / Pi);
    const double TanH = std::tan(Rad(HFovDeg / 2.0 + P.MarginDeg));
    const double TanV = std::tan(Rad(P.VFovDeg / 2.0 + P.MarginDeg));
    const double AzRatio = std::fabs(Out.XCam / Out.ZCam);
    const double ElRatio = std::fabs(Out.YCam / Out.ZCam);
    Out.bVisible = (AzRatio <= TanH) && (ElRatio <= TanV);
    return Out;
}

// Piecewise hazard increment between two ages of the same observation (a0 -> a1, a1 >= a0):
//   lambda_live on the part of [a0, a1] below tau_s, lambda_post (state of the entity in this
//   interval) on the part above tau_s. Summing these increments gives int lambda(sigma(s)) ds,
//   so b = exp(-integral) is continuous across state changes (C0).
inline double PiecewiseHazardIncrement(double A0, double A1, double TauS, double LambdaLive, double LambdaPost)
{
    const double SegLive = std::fmax(0.0, std::fmin(A1, TauS) - std::fmin(A0, TauS));
    const double SegPost = std::fmax(0.0, std::fmax(0.0, A1 - TauS) - std::fmax(0.0, A0 - TauS));
    return LambdaLive * SegLive + LambdaPost * SegPost;
}
} // namespace PorceEpistemic
