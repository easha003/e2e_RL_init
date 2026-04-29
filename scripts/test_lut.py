from e2e_rl_v2v.luts.reliability_lut import ReliabilityLUT, dup_success_probability

rf_lut = ReliabilityLUT.from_json("artifacts/luts/rf_timely_lut.json")
vlc_lut = ReliabilityLUT.from_json("artifacts/luts/vlc_timely_lut.json")

print("RF K values:", rf_lut.p_timely_by_k.keys())
print("VLC K values:", vlc_lut.p_timely_by_k.keys())

p_rf = rf_lut.p_timely(8.0, k=2)
p_vlc = vlc_lut.p_timely(12.0, k=2)
p_dup = dup_success_probability(
    rf_lut.p_timely(8.0, k=1),
    vlc_lut.p_timely(12.0, k=1),
)

print("p_rf:", p_rf)
print("p_vlc:", p_vlc)
print("p_dup:", p_dup)