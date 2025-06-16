import pandas as pd
from copy import deepcopy
import numpy as np
import cv2

from utils import (
    read_video, 
    save_video,
    measure_distance,
    draw_player_stats,
    convert_pixel_distance_to_meters,
    get_center_of_bbox 
)
import constants
from trackers import PlayerTracker, BallTracker
from court_line_detector import CourtLineDetector
from mini_court import MiniCourt
from predict import predict_ball_landing

def _get_court_zone_coords(mini_court_obj):
    net_y = int((mini_court_obj.drawing_key_points[17] + mini_court_obj.drawing_key_points[21]) / 2)
    center_x = int((mini_court_obj.drawing_key_points[0] + mini_court_obj.drawing_key_points[2]) / 2)
    left_sideline_x = mini_court_obj.drawing_key_points[8]
    right_sideline_x = mini_court_obj.drawing_key_points[12]
    court_left_boundary_x = mini_court_obj.drawing_key_points[0]
    court_right_boundary_x = mini_court_obj.drawing_key_points[2]
    player2_baseline_y = mini_court_obj.drawing_key_points[1]
    player1_baseline_y = mini_court_obj.drawing_key_points[5]
    player2_service_line_y = mini_court_obj.drawing_key_points[17]
    player1_service_line_y = mini_court_obj.drawing_key_points[21]
    return {
        'net_y': net_y,
        'center_x': center_x,
        'left_sideline_x': left_sideline_x,
        'right_sideline_x': right_sideline_x,
        'player2_baseline_y': player2_baseline_y,
        'player1_baseline_y': player1_baseline_y,
        'player2_service_line_y': player2_service_line_y,
        'player1_service_line_y': player1_service_line_y,
        'court_left_boundary_x': court_left_boundary_x,
        'court_right_boundary_x': court_right_boundary_x
    }

def _classify_shot_placement(landing_pos_mini_court, player_shot_ball, court_zones):
    lx, ly = landing_pos_mini_court
    placement_depth = "Unknown_Depth"
    placement_direction = "Unknown_Direction"
    net_y = court_zones['net_y']
    p2_baseline_y = court_zones['player2_baseline_y']
    p1_baseline_y = court_zones['player1_baseline_y']
    p2_service_line_y = court_zones['player2_service_line_y']
    p1_service_line_y = court_zones['player1_service_line_y']
    center_x = court_zones['center_x']
    left_sideline_x = court_zones['left_sideline_x']
    right_sideline_x = court_zones['right_sideline_x']

    if player_shot_ball == 1:
        if ly < p2_baseline_y:
            placement_depth = "Out_Long"
        elif ly < p2_service_line_y:
            placement_depth = "Deep"
        else:
            placement_depth = "Short"
    elif player_shot_ball == 2:
        if ly > p1_baseline_y:
            placement_depth = "Out_Long"
        elif ly > p1_service_line_y:
            placement_depth = "Deep"
        else:
            placement_depth = "Short"

    if player_shot_ball == 1:
        if lx < center_x:
            placement_direction = "Cross-Court"
        else:
            placement_direction = "Down-the-Line"
    elif player_shot_ball == 2:
        if lx > center_x:
            placement_direction = "Cross-Court"
        else:
            placement_direction = "Down-the-Line"

    if lx < left_sideline_x or lx > right_sideline_x:
        placement_direction = "Out_Wide"

    net_band_tolerance = 20
    if abs(ly - net_y) < net_band_tolerance:
        placement_depth = "Net"

    if placement_depth == "Net":
        return "Net"
    elif placement_depth == "Out_Long":
        return "Out_Long"
    elif placement_direction == "Out_Wide":
        return "Out_Wide"
    else:
        return f"{placement_depth}_{placement_direction}"

def main():
    input_video_path = "input_videos/input_video.mp4"
    video_frames = read_video(input_video_path)

    player_tracker = PlayerTracker(model_path='yolov8x')
    ball_tracker = BallTracker(model_path='models/yolo5_last.pt')

    player_detections = player_tracker.detect_frames(
        video_frames, read_from_stub=True, stub_path="tracker_stubs/player_detections.pkl"
    )
    ball_detections = ball_tracker.detect_frames(
        video_frames, read_from_stub=True, stub_path="tracker_stubs/ball_detections.pkl"
    )
    ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)

    court_model_path = "models/keypoints_model.pth"
    court_line_detector = CourtLineDetector(court_model_path)
    court_keypoints = court_line_detector.predict(video_frames[0])

    player_detections = player_tracker.choose_and_filter_players(court_keypoints, player_detections)
    mini_court = MiniCourt(video_frames[0])
    ball_shot_frames = ball_tracker.get_ball_shot_frames(ball_detections)

    player_mini_court_detections, ball_mini_court_detections_list = mini_court.convert_bounding_boxes_to_mini_court_coordinates(
        player_detections, ball_detections, court_keypoints
    )

    print("Type of ball_mini_court_detections_list:", type(ball_mini_court_detections_list))
    print("First 3 elements:", ball_mini_court_detections_list[:3])
    # Build a dict: frame -> (x, y) for ball id 1
    ball_mini_court_detections_dict = {
        i: coords_dict[1] for i, coords_dict in enumerate(ball_mini_court_detections_list) if 1 in coords_dict
    }
    print("Ball mini court detections (first 5 items):", list(ball_mini_court_detections_dict.items())[:5])

    player_stats_data = [{
        'frame_num': 0,
        'player_1_number_of_shots': 0,
        'player_1_total_shot_speed': 0,
        'player_1_last_shot_speed': 0,
        'player_1_total_player_speed': 0,
        'player_1_last_player_speed': 0,
        'player_2_number_of_shots': 0,
        'player_2_total_shot_speed': 0,
        'player_2_last_shot_speed': 0,
        'player_2_total_player_speed': 0,
        'player_2_last_player_speed': 0,
    }]
    shot_details = []
    court_zones = _get_court_zone_coords(mini_court)

    for ball_shot_ind in range(len(ball_shot_frames) - 1):
        start_frame = ball_shot_frames[ball_shot_ind]
        end_frame = ball_shot_frames[ball_shot_ind + 1]
        print(f"Shot {ball_shot_ind+1}: start_frame={start_frame}, end_frame={end_frame}")

        if start_frame not in ball_mini_court_detections_dict or end_frame not in ball_mini_court_detections_dict:
            print(f"Skipping shot {ball_shot_ind+1}: Missing ball data for start_frame {start_frame} or end_frame {end_frame}")
            continue

        ball_shot_time_in_seconds = (end_frame - start_frame) / 24
        if ball_shot_time_in_seconds == 0:
            print(f"Skipping shot {ball_shot_ind+1}: Shot time is zero (start_frame == end_frame).")
            continue

        distance_covered_by_ball_pixels = measure_distance(
            ball_mini_court_detections_dict[start_frame], ball_mini_court_detections_dict[end_frame]
        )
        distance_covered_by_ball_meters = convert_pixel_distance_to_meters(
            distance_covered_by_ball_pixels, constants.DOUBLE_LINE_WIDTH, mini_court.get_width_of_mini_court()
        )
        speed_of_ball_shot = distance_covered_by_ball_meters / ball_shot_time_in_seconds * 3.6

        player_positions = player_mini_court_detections[start_frame]
        if not player_positions:
            print(f"Skipping shot {ball_shot_ind+1}: No player positions detected at start_frame {start_frame}")
            continue

        player_shot_ball = min(
            player_positions.keys(),
            key=lambda player_id: measure_distance(player_positions[player_id], ball_mini_court_detections_dict[start_frame])
        )
        opponent_player_id = 1 if player_shot_ball == 2 else 2

        if opponent_player_id not in player_mini_court_detections[start_frame] or \
           opponent_player_id not in player_mini_court_detections[end_frame]:
            print(f"Skipping shot {ball_shot_ind+1}: Missing opponent player data for frame {start_frame} or {end_frame}")
            continue

        distance_covered_by_opponent_pixels = measure_distance(
            player_mini_court_detections[start_frame][opponent_player_id],
            player_mini_court_detections[end_frame][opponent_player_id]
        )
        distance_covered_by_opponent_meters = convert_pixel_distance_to_meters(
            distance_covered_by_opponent_pixels, constants.DOUBLE_LINE_WIDTH, mini_court.get_width_of_mini_court()
        )
        speed_of_opponent = distance_covered_by_opponent_meters / ball_shot_time_in_seconds * 3.6

        current_player_stats = deepcopy(player_stats_data[-1])
        current_player_stats['frame_num'] = start_frame
        current_player_stats[f'player_{player_shot_ball}_number_of_shots'] += 1
        current_player_stats[f'player_{player_shot_ball}_total_shot_speed'] += speed_of_ball_shot
        current_player_stats[f'player_{player_shot_ball}_last_shot_speed'] = speed_of_ball_shot
        current_player_stats[f'player_{opponent_player_id}_total_player_speed'] += speed_of_opponent
        current_player_stats[f'player_{opponent_player_id}_last_player_speed'] = speed_of_opponent
        player_stats_data.append(current_player_stats)

        # --- AI Ball Landing Prediction at shot boundary (keep for stats) ---
        N = 3
        ball_traj = []
        for f in range(end_frame - 1, max(start_frame - 1, end_frame - N - 1), -1):
            if f in ball_mini_court_detections_dict:
                ball_traj.append((f, ball_mini_court_detections_dict[f]))
            if len(ball_traj) == N:
                break
        ball_traj.reverse()
        if len(ball_traj) == N:
            if player_shot_ball == 1:
                target_y = court_zones['player2_baseline_y']
            else:
                target_y = court_zones['player1_baseline_y']
            predicted_landing = predict_ball_landing(ball_traj, target_y)
        else:
            predicted_landing = None
        # --- END AI Ball Landing Prediction ---

        ball_landing_pos = ball_mini_court_detections_dict[end_frame]
        placement_category = _classify_shot_placement(ball_landing_pos, player_shot_ball, court_zones)
        shot_details.append({
            'frame_num': start_frame,
            'shot_id': ball_shot_ind + 1,
            'player_id': player_shot_ball,
            'ball_speed_kmh': speed_of_ball_shot,
            'landing_x_mini': ball_landing_pos[0],
            'landing_y_mini': ball_landing_pos[1],
            'placement_category': placement_category,
            'predicted_landing_x': predicted_landing[0] if predicted_landing else None,
            'predicted_landing_y': predicted_landing[1] if predicted_landing else None
        })

    player_stats_data_df = pd.DataFrame(player_stats_data)
    frames_df = pd.DataFrame({'frame_num': list(range(len(video_frames)))})
    player_stats_data_df = pd.merge(frames_df, player_stats_data_df, on='frame_num', how='left')
    player_stats_data_df = player_stats_data_df.ffill()
    player_stats_data_df['player_1_average_shot_speed'] = player_stats_data_df['player_1_total_shot_speed'] / player_stats_data_df['player_1_number_of_shots']
    player_stats_data_df['player_2_average_shot_speed'] = player_stats_data_df['player_2_total_shot_speed'] / player_stats_data_df['player_2_number_of_shots']
    player_stats_data_df['player_1_average_player_speed'] = player_stats_data_df['player_1_total_player_speed'] / player_stats_data_df['player_1_number_of_shots']
    player_stats_data_df['player_2_average_player_speed'] = player_stats_data_df['player_2_total_player_speed'] / player_stats_data_df['player_2_number_of_shots']
    player_stats_data_df = player_stats_data_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    player_stats_data_df.to_csv("output_videos/player_stats_data.csv", index=False)
    print("saved player stats data to csv")

    shot_details_df = pd.DataFrame(shot_details)
    print("\n--- Sample of shot_details_df (first 5 rows) ---")
    print(shot_details_df.head())
    print("\n--- Min/Max Landing Coordinates ---")
    if not shot_details_df.empty:
        print(f"Min X: {shot_details_df['landing_x_mini'].min()}, Max X: {shot_details_df['landing_x_mini'].max()}")
        print(f"Min Y: {shot_details_df['landing_y_mini'].min()}, Max Y: {shot_details_df['landing_y_mini'].max()}")
    else:
        print("No shots recorded in shot_details_df.")
    shot_details_df.to_csv("output_videos/shot_landing_data.csv", index=False)
    print("Shot landing data saved to output_videos/shot_landing_data.csv")

    # Draw output
    output_video_frames = player_tracker.draw_bboxes(video_frames, player_detections)
    output_video_frames = ball_tracker.draw_bboxes(output_video_frames, ball_detections)
    output_video_frames = court_line_detector.draw_keypoints_on_video(output_video_frames, court_keypoints)
    output_video_frames = mini_court.draw_mini_court(output_video_frames)
    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames, player_mini_court_detections)
    # Wrap ball positions for drawing
    ball_points_for_draw = {frame: {1: pos} for frame, pos in ball_mini_court_detections_dict.items()}
    output_video_frames = mini_court.draw_points_on_mini_court(output_video_frames, ball_points_for_draw, color=(0, 255, 255))

    # --- Predict and draw landing every frame ---
    N = 5  # Use more points for smoother prediction
    for frame_idx in range(N, len(output_video_frames)):
        traj = []
        for offset in range(N):
            f = frame_idx - offset
            if f in ball_mini_court_detections_dict:
                traj.append((f, ball_mini_court_detections_dict[f]))
        if len(traj) == N:
            traj.reverse()
            y_start = traj[0][1][1]
            y_end = traj[-1][1][1]
            if y_end < y_start:
                target_y = court_zones['player2_baseline_y']
            else:
                target_y = court_zones['player1_baseline_y']
            pred = predict_ball_landing(traj, target_y)
            
            # Get frame dimensions for validation
            frame_height, frame_width, _ = output_video_frames[frame_idx].shape

            if pred:
                # Ensure native Python int for OpenCV and validate
                def to_native_int(val):
                    if hasattr(val, 'item'):
                        return float(val.item()) # Keep as float for now, convert to int after validation
                    return float(val)

                x_float = to_native_int(pred[0])
                y_float = to_native_int(pred[1])

                # Validate coordinates
                # Add a small buffer to bounds for safety (e.g., 50 pixels)
                buffer_x = 50
                buffer_y = 50

                is_x_valid = -buffer_x <= x_float <= frame_width + buffer_x
                is_y_valid = -buffer_y <= y_float <= frame_height + buffer_y

                if is_x_valid and is_y_valid:
                    x = int(x_float)
                    y = int(y_float)
                    # Draw a larger blue circle for prediction
                    cv2.circle(output_video_frames[frame_idx], (x, y), 15, (255, 0, 0), 4)
                    # Draw a cross at the predicted point
                    cv2.line(output_video_frames[frame_idx], (x-10, y), (x+10, y), (255, 0, 0), 2)
                    cv2.line(output_video_frames[frame_idx], (x, y-10), (x, y+10), (255, 0, 0), 2)
                    # Add a label
                    cv2.putText(output_video_frames[frame_idx], "Predicted Landing", (x+18, y-18),
                                 cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                else:
                    print(f"Skipping drawing predicted landing at frame {frame_idx}: Out of bounds coordinates ({x_float}, {y_float})")
            else:
                print(f"Skipping drawing predicted landing at frame {frame_idx}: No prediction returned.")


    output_video_frames = draw_player_stats(output_video_frames, player_stats_data_df)
    for i, frame in enumerate(output_video_frames):
        cv2.putText(frame, f"Frame: {i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    save_video(output_video_frames, "output_videos/output_video.avi")

    # --- Add Terminal Output for Player Comparison ---
    print("\n--- Player Performance Summary ---")

    # Get the last row for overall statistics
    final_stats = player_stats_data_df.iloc[-1]

    player1_shots = final_stats['player_1_number_of_shots']
    player2_shots = final_stats['player_2_number_of_shots']
    player1_avg_shot_speed = final_stats['player_1_average_shot_speed']
    player2_avg_shot_speed = final_stats['player_2_average_shot_speed']
    player1_avg_player_speed = final_stats['player_1_average_player_speed']
    player2_avg_player_speed = final_stats['player_2_average_player_speed']

    print(f"Player 1: {player1_shots} shots, Avg Shot Speed: {player1_avg_shot_speed:.2f} km/h, Avg Player Speed: {player1_avg_player_speed:.2f} km/h")
    print(f"Player 2: {player2_shots} shots, Avg Shot Speed: {player2_avg_shot_speed:.2f} km/h, Avg Player Speed: {player2_avg_player_speed:.2f} km/h")

    # Compare shot count
    if player1_shots > player2_shots:
        print(f"Player 1 took more shots ({player1_shots}) than Player 2 ({player2_shots}).")
    elif player2_shots > player1_shots:
        print(f"Player 2 took more shots ({player2_shots}) than Player 1 ({player1_shots}).")
    else:
        print("Both players took an equal number of shots.")

    # Compare average shot speed
    if player1_avg_shot_speed > player2_avg_shot_speed:
        print(f"Player 1 has a higher average shot speed ({player1_avg_shot_speed:.2f} km/h) than Player 2 ({player2_avg_shot_speed:.2f} km/h).")
    elif player2_avg_shot_speed > player1_avg_shot_speed:
        print(f"Player 2 has a higher average shot speed ({player2_avg_shot_speed:.2f} km/h) than Player 1 ({player1_avg_shot_speed:.2f} km/h).")
    else:
        print("Both players have similar average shot speeds.")

    # Compare average player speed (movement on court)
    if player1_avg_player_speed > player2_avg_player_speed:
        print(f"Player 1 moved more on the court (avg speed: {player1_avg_player_speed:.2f} km/h) than Player 2 ({player2_avg_player_speed:.2f} km/h).")
    elif player2_avg_player_speed > player1_avg_player_speed:
        print(f"Player 2 moved more on the court (avg speed: {player2_avg_player_speed:.2f} km/h) than Player 1 ({player1_avg_player_speed:.2f} km/h).")
    else:
        print("Both players moved similarly on the court.")

    # You can add more comparisons, e.g., based on placement categories from shot_details_df

if __name__ == "__main__":
    main()