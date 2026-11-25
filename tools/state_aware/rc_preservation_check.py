import argparse
import json
from pathlib import Path

import numpy as np

import rc_calibrate as C
import rc_preservation as P
from rc_guard_quality_check import measure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("preserve existing metric validation evidence")
    rows = {}
    error = np.tile([-2., 2.], (16, 8))
    s = P.stats(error)
    assert s["mean"] == 0 and s["mae"] == 2 and s["shortfall"] == s["overshoot"] == 1 and s["abs_max"] == 2
    assert P.stats(np.array([]))["mae"] is None
    rows["signed_cancellation"] = s
    baseline = np.broadcast_to(np.array([80., 30., 10.])[:, None, None], (3, 12, 12)).copy()
    candidate = baseline.copy()
    candidate[:, :, 4:8] = 0
    candidate[:, :, 8:] = P.luminance(baseline)[:, 8:]
    colour = P.colour(baseline, baseline, candidate)
    assert colour["source_support_pixels"] == 144 and colour["candidate"]["darkened"] == 48
    assert colour["candidate"]["bright_neutralized"] == 48 and colour["candidate"]["lost_fraction"] == 2/3
    assert colour["ratio_undefined_candidate_pixels"] == 48 and colour["chroma_ratio_error"]["count"] == 96
    assert colour["hue_error_degrees"]["count"] == 48 and colour["hue_error_degrees"]["abs_max"] < 1e-10
    assert not P.chromaticity(np.zeros_like(baseline))[3].any()
    rows["colour_support_loss"] = colour

    def rgb_at_radius(radius):
        u, v = P.WHITE_UV + [radius, 0]
        return np.linalg.solve(P.XYZ, [9*u*40/(4*v), 40, (12-3*u-20*v)*40/(4*v)])

    a = np.stack([rgb_at_radius(.01), rgb_at_radius(.02)], axis=1)[:, None, :]
    b = np.stack([rgb_at_radius(0), rgb_at_radius(.03)], axis=1)[:, None, :]
    hidden = P.colour(a, a, b)
    assert abs(hidden["chroma_ratio_error"]["mean"]+.25) < 1e-10
    assert hidden["candidate"]["bright_neutralized"] == 1 and hidden["chroma_ratio_p05"] < .1
    rows["ratio_of_means_counterexample"] = hidden
    y, x = np.indices((64, 64))
    q = 500 + 2*np.sin(2*np.pi*x/8) + np.cos(2*np.pi*y/11)
    inverse = lambda codes: C.pq_decode(codes/1023)
    clean = inverse(q)
    double = P.structure(clean, clean, inverse(500+2*(q-500)))["all"]
    assert abs(double["correlation_gain"]-2) < 1e-6 and double["orthogonal_error_rms_pq"] < 1e-6
    assert double["residual_error_pq"]["rms"] > .1
    noise = np.sin(2*np.pi*x/5)+np.cos(2*np.pi*y/7)
    ha, hn = P.highpass(q)[1:-1, 1:-1], P.highpass(noise)[1:-1, 1:-1]
    coefficient = float(np.sum(ha*hn)/np.sum(ha*ha))
    changed = inverse(q+noise-coefficient*(q-500))
    orthogonal = P.structure(clean, clean, changed)["all"]
    assert abs(orthogonal["correlation_gain"]-1) < 1e-6 and orthogonal["orthogonal_error_rms_pq"] > .1
    assert abs(orthogonal["orthogonal_error_rms_pq"]-orthogonal["residual_error_pq"]["rms"]) < 1e-6
    rows["gain_is_not_fidelity"] = {"double_gain": double, "orthogonal_damage": orthogonal}
    flat_q = q.copy()
    flat_q[20:28, 20:28] = q[20:28, 20:28].mean()
    patches = P.patch_contrast(clean, inverse(flat_q), {"flattened_highlight": [20, 20, 28, 28], "unchanged": [4, 4, 12, 12]})
    assert patches["flattened_highlight"]["candidate_contrast_pq"] < 1e-6
    assert patches["flattened_highlight"]["error_pq"]["rms"] > .1
    assert abs(patches["unchanged"]["contrast_ratio"]-1) < 1e-10
    rows["localized_flattening"] = patches
    flat = np.full_like(clean, inverse(np.array(500.)))
    contamination = P.contamination(clean, inverse(q+noise), flat, flat)
    assert contamination["candidate_response_energy_pq2"] == 0 and contamination["baseline_response_energy_pq2"] > 0
    assert contamination["clean_structure"]["all"]["residual_error_pq"]["rms"] > .1
    rows["signal_deletion_is_not_denoising"] = contamination
    constant = P.patch_contrast(flat, flat, {"constant": [0, 0, 64, 64]})["constant"]
    assert constant["reference_contrast_pq"] == 0 and constant["contrast_ratio"] is None
    near_flat = flat.copy()
    near_flat[8, 8] += 1e-6
    tiny = P.patch_contrast(near_flat, near_flat, {"near_flat": [0, 0, 64, 64]})["near_flat"]
    assert tiny["reference_contrast_pq"] > 0 and tiny["contrast_ratio"] == 1
    rows["constant_patch_has_undefined_ratio"] = {"constant": constant, "genuine_small_contrast": tiny}
    source_rgb = np.full((3, 16, 16), 50.)
    chroma = (1-2*(np.indices((16, 16))[1] % 2))*20
    source_rgb[0] += chroma
    source_rgb[1] -= chroma*P.W[0]/P.W[1]
    neutral = np.full_like(source_rgb, 50.)
    formation_loss = P.attribution(source_rgb, neutral, neutral, neutral, neutral, {"whole": [0, 0, 16, 16]})
    exposed = formation_loss["source_relative_diagnostics"]["formed"]
    assert exposed["colour"]["source_support_pixels"] > 0
    assert exposed["colour"]["candidate"]["bright_neutralized"] == exposed["colour"]["source_support_pixels"]
    assert exposed["Y_error_nits"]["all"]["abs_max"] < 1e-12
    assert formation_loss["stages"]["total_delivery"]["rgb_error_nits"]["mae"] == 0
    rows["pre_guard_isoluminant_colour_loss"] = exposed
    previous = np.sin(x/3)+y/10
    current = np.zeros_like(previous)
    current[:, 1:] = previous[:, :-1]
    moved = P.temporal(current, previous, .125, (1, 0))
    assert moved["step"]["mae"] == 0 and moved["step"]["count"] == 64*63
    assert P.temporal(current, previous, .125)["step"]["mae"] > 0
    rate = P.temporal(current+3*.125, previous, .125, (1, 0))
    assert abs(rate["rate"]["mean"]-3) < 1e-12
    rate2 = P.temporal(current+3*.0625, previous, .0625, (1, 0))
    assert abs(rate2["rate"]["mean"]-3) < 1e-12
    reset = P.temporal(current, previous, 0, cut=True)
    assert reset["step"] is None and reset["reason"] == "cut_reset"
    rows["known_translation_and_unequal_time"] = {"transported": moved, "rate": rate, "reset": reset}
    formed = np.broadcast_to(np.array([50., 50., 50.])[:, None, None], (3, 16, 16)).copy()
    formed[0, :, ::2] += 20
    formed[0, :, 1::2] -= 20
    plain = np.repeat(np.repeat(formed.reshape(3, 8, 2, 8, 2).mean((2, 4)), 2, axis=1), 2, axis=2)
    attribution = P.attribution(formed, formed, formed, plain, plain, {"whole": [0, 0, 16, 16]})
    assert attribution["stages"]["delivered_guard"]["rgb_error_nits"]["mae"] == 0
    assert attribution["stages"]["total_delivery"]["rgb_error_nits"]["mae"] > 0
    rows["shared420_damage_does_not_cancel"] = {name: row["rgb_error_nits"] for name, row in attribution["stages"].items()}
    old_surface, _ = measure(np.full((3, 8, 8), .5), np.full((3, 8, 8), .51), 0)
    assert old_surface["measurement_schema"] == P.SCHEMA and old_surface["Y_error_nits"]["overshoot"] > 0
    invalid = [lambda: P.stats(np.array([np.nan])), lambda: P.colour(baseline, baseline, -candidate),
               lambda: P.temporal(current, previous, 0), lambda: P.temporal(current, previous, .1, (.5, 0)),
               lambda: P.structure(clean, clean, np.zeros((3, 3)))]
    for call in invalid:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid metric input accepted")
    result = {"schema": "rc-preservation-validation/1", "scope": "measurement sensitivity and arithmetic, not quality tolerances",
              "measurement_schema": P.SCHEMA, "measurement_sha256": C.sha(P.__file__), "checker_sha256": C.sha(__file__),
              "numeric_fixture_tolerance_pq": 1e-6, "invalid_cases_rejected": len(invalid), "rows": rows, "passes": True}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"passes": True, "counterexamples": list(rows), "invalid_cases_rejected": len(invalid)}))


if __name__ == "__main__":
    main()
