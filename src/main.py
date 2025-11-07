import os
import csv
import argparse
import cv2
import sys

from .segmentation import segment_frame
from .tracking import Tracker

def main():
    ap = argparse.ArgumentParser(description="Bubble Counter - Count unique bubbles in video with merge/split tracking")
    ap.add_argument("--video", required=True, help="Path to input video file")
    ap.add_argument("--invert", type=int, default=0, help="Invert threshold if bubbles are dark (0 or 1)")
    ap.add_argument("--out", default="data/output", help="Output directory for results")
    ap.add_argument("--save_annot", type=int, default=1, help="Save annotated video (0 or 1)")
    ap.add_argument("--dist_gate", type=float, default=50.0, help="Maximum distance for track matching (pixels)")
    ap.add_argument("--iou_gate", type=float, default=0.15, help="Minimum IoU for merge/split detection")
    ap.add_argument("--use_kalman", type=int, default=1, help="Use Kalman filtering for motion prediction (0 or 1)")
    ap.add_argument("--min_area", type=int, default=20, help="Minimum area for a segment to be considered a bubble")
    ap.add_argument("--min_circularity", type=float, default=0.3, help="Minimum circularity (0-1) to filter non-bubble shapes. 1.0=perfect circle")
    ap.add_argument("--show_progress", type=int, default=1, help="Show progress updates (0 or 1)")
    ap.add_argument("--skip_frames", type=int, default=1, help="Process every Nth frame (1=all, 2=every other, etc.)")
    ap.add_argument("--scale", type=float, default=1.0, help="Downscale factor (0.5 = half size, 1.0 = original)")
    args = ap.parse_args()

    # Validate inputs
    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}", file=sys.stderr)
        sys.exit(1)
    
    if args.invert not in [0, 1]:
        print(f"Warning: --invert should be 0 or 1, got {args.invert}. Using 0.", file=sys.stderr)
        args.invert = 0
    
    if args.save_annot not in [0, 1]:
        print(f"Warning: --save_annot should be 0 or 1, got {args.save_annot}. Using 1.", file=sys.stderr)
        args.save_annot = 1

    os.makedirs(args.out, exist_ok=True)

    print(f"Opening video: {args.video}")
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        print("Warning: Could not determine total frame count. Progress will not be shown.")
        total_frames = None

    print(f"Video properties: {W}x{H} @ {fps:.2f} fps, {total_frames} frames")
    
    # Calculate effective frame count with skipping
    effective_frames = total_frames // args.skip_frames if total_frames else None
    if args.scale != 1.0:
        new_w, new_h = int(W * args.scale), int(H * args.scale)
        print(f"Optimizations: Skip {args.skip_frames} frames, Scale {args.scale}x ({new_w}x{new_h}), Effective frames: {effective_frames}")
    elif args.skip_frames > 1:
        print(f"Optimizations: Skip {args.skip_frames} frames, Effective frames: {effective_frames}")
    else:
        print("Processing all frames at original resolution")

    # Video writing commented out - was causing corrupted files and slowing down processing
    # writer = None
    # if args.save_annot:
    #     fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    #     output_video_path = os.path.join(args.out, "annotated.mp4")
    #     writer = cv2.VideoWriter(output_video_path, fourcc, fps, (W, H))
    #     if not writer.isOpened():
    #         print(f"Warning: Could not open video writer. Annotated video will not be saved.", file=sys.stderr)
    #         writer = None

    csv_path = os.path.join(args.out, "counts.csv")
    csv_file = open(csv_path, "w", newline="")
    csvw = csv.writer(csv_file)
    csvw.writerow(["frame", "num_segments", "unique_bubbles", "events"])

    tracker = Tracker(dist_gate=args.dist_gate, iou_gate=args.iou_gate, use_kalman=bool(args.use_kalman))

    fidx = 0
    print("Processing frames...")
    
    try:
        processed_fidx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            
            # Skip frames for speed
            if fidx % args.skip_frames != 0:
                fidx += 1
                continue

            # Downscale for speed if requested
            if args.scale != 1.0:
                new_w, new_h = int(W * args.scale), int(H * args.scale)
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

            # Progress indicator (update less frequently for speed - every 5%)
            if args.show_progress and effective_frames and (processed_fidx % max(1, effective_frames // 20) == 0 or processed_fidx == effective_frames - 1):
                progress = (processed_fidx + 1) / effective_frames * 100
                print(f"  Frame {fidx + 1} (processed {processed_fidx + 1}/{effective_frames}) ({progress:.1f}%)", end="\r")

            seg = segment_frame(frame, invert=bool(args.invert), min_area=args.min_area, min_circularity=args.min_circularity)
            unique_count, events = tracker.update(seg, processed_fidx)

            # Video annotation code commented out for speed
            # if writer is not None:
            #     vis = frame.copy()
            #     # draw contours
            #     for cnt in seg["contours"]:
            #         cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2)
            #     # draw tracks
            #     for t in tracker.tracks.values():
            #         if not t.alive:
            #             continue
            #         x, y = int(t.centroid[0]), int(t.centroid[1])
            #         cv2.circle(vis, (x, y), 3, (255, 0, 0), -1)
            #         cv2.putText(
            #             vis,
            #             f"T{t.track_id}/C{t.cluster_id}",
            #             (x + 5, y - 5),
            #             cv2.FONT_HERSHEY_SIMPLEX,
            #             0.5,
            #             (50, 200, 255),
            #             1,
            #         )
            #     cv2.putText(vis, f"Unique: {unique_count}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            #     writer.write(vis)

            csvw.writerow([fidx, len(seg["masks"]), unique_count, " | ".join(events)])
            fidx += 1
            processed_fidx += 1

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
    except Exception as e:
        print(f"\nError during processing: {e}", file=sys.stderr)
        raise
    finally:
        cap.release()
        # Video writer commented out
        # if writer is not None:
        #     writer.release()
        
        # Calculate and write final summary
        total_unique = tracker.get_total_unique_bubbles()
        final_alive = tracker.get_current_unique_bubbles()
        
        csvw.writerow([])  # Empty row separator
        csvw.writerow(["SUMMARY"])
        csvw.writerow(["total_frames_in_video", fidx])
        csvw.writerow(["frames_processed", processed_fidx])
        csvw.writerow(["frame_skip", args.skip_frames])
        csvw.writerow(["scale_factor", args.scale])
        csvw.writerow(["total_unique_bubbles", total_unique])
        csvw.writerow(["final_alive_bubbles", final_alive])
        
        csv_file.close()
        
        print(f"\nProcessing complete!")
        print(f"  Total frames in video: {fidx}")
        print(f"  Frames processed: {processed_fidx} (skip={args.skip_frames}, scale={args.scale}x)")
        print(f"  Total unique bubbles detected: {total_unique}")
        print(f"  Bubbles alive at end: {final_alive}")
        print(f"\nResults saved to:")
        print(f"  - {csv_path}")

if __name__ == "__main__":
    main()
