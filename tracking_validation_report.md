# Tracking validation report (draft, 16 videos)

Configuration: YOLO11s-pose, imgsz 640, conf 0.25, NMS IoU 0.30, max_det 5, ByteTrack.

Source: figures from the project handoff. `no_fall__s_n_467`, `fall__s_f14_cam6` and `fall__c_n_139` were checked against notebook data and match on tracked frames, ID count and multi-track frames. `no_fall__s_d_0007` and `fall__c_n_488` were rerun: the second matches, the first has 14 multi-track frames instead of 11 (the table keeps the original 11). The other 11 videos have not been re-checked.

Gaps inside tracks in `no_fall__s_n_467` (frames without that ID between its first and last): ID1: 0, ID2: 7, ID3: 1, ID6: 10, ID14: 8. The tracks in `fall__c_n_139` have none.

This is a small diagnostic sample, not a representative tracking benchmark. Coverage means frames with at least one tracked person. It does not show that the right person was tracked.

## Summary

| Group | Videos | Frames | Tracked | Mean coverage per video | Frame-weighted coverage |
|---|---:|---:|---:|---:|---:|
| First set | 6 | 713 | 710 | 99.68% | 99.58% |
| Additional set | 10 | 805 | 782 | 93.31% | 97.14% |
| All | 16 | 1518 | 1492 | 95.70% | 98.29% |

## Per video

Cause: **Detector**, **Tracking**, **Unresolved**, or **-** (no problem seen in the metrics).

| Video | Class | Frames | Tracked | Coverage | IDs | Multi-track frames | Track durations (frames) | Confirmed | Hypothesis / open | Cause |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| no_fall__b_n_315 | NO_FALL | 240 | 238 | 99.17% | 1 | 0 | 238 | 2 frames untracked | Missed frames not examined | Unresolved |
| no_fall__s_d_0007 | NO_FALL | 180 | 180 | 100% | 2 | 11 | ID1: 180, ID3: 14 (rerun) | ID 3 is a real, partly visible person (user checked); boxes do not overlap in the rerun | Rerun gave 14 multi-track frames, the original run 11; reason not examined | - |
| no_fall__w0319 | NO_FALL | 56 | 56 | 100% | 1 | 0 | 56 | | | - |
| fall__20240919202834 | FALL | 57 | 57 | 100% | 1 | 0 | 57 | | | - |
| fall__c_n_488 | FALL | 90 | 89 | 98.89% | 2 | 2 | ID1: 87, ID4: 4 (rerun) | Boxes are not nested (max containment 0.450); user describes a person sleeping on the floor | The two boxes may be parts of one body; ID 4 continues after ID 1 ends at frame 88, possible identity change; missed frame not examined | Unresolved |
| fall__s_n_165 | FALL | 90 | 90 | 100% | 1 | 0 | 90 | | | - |
| no_fall__s_m_95 | NO_FALL | 48 | 48 | 100% | 1 | 0 | 48 | | | - |
| no_fall__r0141 | NO_FALL | 57 | 57 | 100% | 1 | 0 | 57 | | | - |
| no_fall__w0021 | NO_FALL | 56 | 56 | 100% | 1 | 0 | 56 | | | - |
| no_fall__s_n_467 | NO_FALL | 168 | 168 | 100% | 5 | 167 | ID1: 168, ID2: 161, ID3: 165, ID6: 32, ID14: 74 | IDs 1, 2, 3 occupy separate regions with zero IoU | Whether they are all real people; IDs 6 and 14 may be one fragmented identity (39-frame gap) | Unresolved |
| no_fall__s_n_529 | NO_FALL | 30 | 30 | 100% | 1 | 0 | 30 | | | - |
| fall__20240919201746 | FALL | 56 | 56 | 100% | 1 | 0 | 56 | | | - |
| fall__c_m_47 | FALL | 120 | 120 | 100% | 1 | 0 | 120 | | | - |
| fall__s_f14_cam6 | FALL | 30 | 11 | 36.67% | 1 | 0 | 11 | No raw detection in frames 1 and 14-30 | Frame 2 was detected but not tracked, possibly track start-up | Detector (18 of 19 missed frames) |
| fall__c_n_139 | FALL | 90 | 88 | 97.78% | 5 | 2 | ID1: 3, ID2: 7, ID3: 12, ID5: 66, ID7: 2 | ID 7 is a nested duplicate of ID 5 (frames 39-40, containment 0.992) | IDs 1, 2, 3, 5 may be one person fragmented; missed frames (4 and 12) not examined | Detector (duplicate box); rest unresolved |
| fall__s_d_0177 | FALL | 150 | 148 | 98.67% | 1 | 0 | 148 | 2 frames untracked | Missed frames not examined | Unresolved |

## Duplicate-box filter

Recommendation: do not enable it now.

- In these 16 videos the only confirmed nested duplicate is in `fall__c_n_139`, 2 frames. The other multi-track videos have not all been checked for containment.
- The earlier duplicates in `fall__20240913120745` (not one of the 16) gave one stable ID after setting NMS IoU to 0.30.
- A 0.90 containment threshold would not touch the `fall__c_n_488` boxes (containment at most 0.450).
- It would not repair the ID 1, 2, 3, 5 succession in `fall__c_n_139` or the missed detections in `fall__s_f14_cam6`.

Keep it as an optional step, off by default, until more videos have been checked.
