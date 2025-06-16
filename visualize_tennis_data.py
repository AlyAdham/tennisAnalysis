import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np

# Import MiniCourt and constants to draw court lines on heatmap
import sys
sys.path.append('.') # Ensure current directory is in path to import mini_court
from mini_court import MiniCourt
import constants

# --- Configuration ---
PLAYER_STATS_DATA_FILE = 'output_videos/player_stats_data.csv'
SHOT_LANDING_DATA_FILE = 'output_videos/shot_landing_data.csv'
OUTPUT_GRAPHS_DIR = 'output_graphs'

os.makedirs(OUTPUT_GRAPHS_DIR, exist_ok=True)

def load_data(file_path):
    try:
        df = pd.read_csv(file_path)
        print(f"Data loaded successfully from {file_path}")
        print("DataFrame head:")
        print(df.head())
        print("\nDataFrame columns:")
        print(df.columns.tolist())
        return df
    except FileNotFoundError:
        print(f"Error: Data file not found at {file_path}.")
        print(f"Please ensure 'main.py' has been run to generate the '{os.path.basename(file_path)}' file.")
        return None
    except Exception as e:
        print(f"An error occurred while loading data: {e}")
        return None

def plot_total_shots(df):
    plt.figure(figsize=(8, 5))
    last_row = df.iloc[-1]
    player_1_shots = last_row['player_1_number_of_shots']
    player_2_shots = last_row['player_2_number_of_shots']
    shots_data = pd.DataFrame({
        'Player': ['Player 1', 'Player 2'],
        'Total Shots': [player_1_shots, player_2_shots]
    })
    sns.barplot(x='Player', y='Total Shots', data=shots_data, palette='viridis')
    plt.title('Total Shots by Player')
    plt.ylabel('Number of Shots')
    plt.xlabel('')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'total_shots.png'))

def plot_average_shot_speed(df):
    plt.figure(figsize=(8, 5))
    last_row = df.iloc[-1]
    player_1_avg_shot_speed = last_row['player_1_average_shot_speed']
    player_2_avg_shot_speed = last_row['player_2_average_shot_speed']
    avg_speed_data = pd.DataFrame({
        'Player': ['Player 1', 'Player 2'],
        'Average Shot Speed (km/h)': [player_1_avg_shot_speed, player_2_avg_shot_speed]
    })
    sns.barplot(x='Player', y='Average Shot Speed (km/h)', data=avg_speed_data, palette='plasma')
    plt.title('Average Ball Shot Speed by Player')
    plt.ylabel('Speed (km/h)')
    plt.xlabel('')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'average_shot_speed.png'))

def plot_player_speed_over_time(df):
    plt.figure(figsize=(14, 7))
    plot_df = df[(df['player_1_last_player_speed'] > 0) | (df['player_2_last_player_speed'] > 0)].copy()
    plot_df['time_in_seconds'] = plot_df['frame_num'] / 24
    sns.lineplot(x='time_in_seconds', y='player_1_last_player_speed', data=plot_df, label='Player 1 Speed (Opponent Shot)', marker='o', markersize=4)
    sns.lineplot(x='time_in_seconds', y='player_2_last_player_speed', data=plot_df, label='Player 2 Speed (Opponent Shot)', marker='x', markersize=4)
    plt.title('Player Speed During Opponent\'s Shot Segment Over Time')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Speed (km/h)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'player_speed_over_time.png'))

def plot_average_player_speed(df):
    plt.figure(figsize=(8, 5))
    last_row = df.iloc[-1]
    player_1_avg_player_speed = last_row['player_1_average_player_speed']
    player_2_avg_player_speed = last_row['player_2_average_player_speed']
    avg_speed_data = pd.DataFrame({
        'Player': ['Player 1', 'Player 2'],
        'Average Player Speed (km/h)': [player_1_avg_player_speed, player_2_avg_player_speed]
    })
    sns.barplot(x='Player', y='Average Player Speed (km/h)', data=avg_speed_data, palette='magma')
    plt.title('Average Player Movement Speed During Opponent\'s Shot')
    plt.ylabel('Speed (km/h)')
    plt.xlabel('')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'average_player_speed.png'))

def plot_shot_placement_heatmap(df_shots, video_frame_example):
    if df_shots.empty:
        print("No shot landing data to plot heatmap.")
        return
    plt.figure(figsize=(7, 14))
    mini_court_obj = MiniCourt(video_frame_example)
    all_mini_x = [p for i, p in enumerate(mini_court_obj.drawing_key_points) if i % 2 == 0]
    all_mini_y = [p for i, p in enumerate(mini_court_obj.drawing_key_points) if i % 2 != 0]
    mini_x_min, mini_x_max = min(all_mini_x), max(all_mini_x)
    mini_y_min, mini_y_max = min(all_mini_y), max(all_mini_y)
    data_x_min, data_x_max = df_shots['landing_x_mini'].min(), df_shots['landing_x_mini'].max()
    data_y_min, data_y_max = df_shots['landing_y_mini'].min(), df_shots['landing_y_mini'].max()
    df_shots['landing_x_plot'] = ((df_shots['landing_x_mini'] - data_x_min) / (data_x_max - data_x_min)) * (mini_x_max - mini_x_min) + mini_x_min
    df_shots['landing_y_plot'] = ((df_shots['landing_y_mini'] - data_y_min) / (data_y_max - data_y_min)) * (mini_y_max - mini_y_min) + mini_y_min
    min_x_court, max_x_court = mini_x_min, mini_x_max
    min_y_court, max_y_court = mini_y_min, mini_y_max
    bins_x = int(mini_court_obj.court_drawing_width / 10)
    bins_y = int(mini_court_obj.drawing_rectangle_height / 10)
    hist, _, _ = np.histogram2d(
        df_shots['landing_x_plot'], 
        df_shots['landing_y_plot'], 
        bins=[bins_x, bins_y],
        range=[[min_x_court, max_x_court], [min_y_court, max_y_court]]
    )
    plt.imshow(hist.T, origin='upper', extent=[min_x_court, max_x_court, max_y_court, min_y_court], 
               cmap='hot_r', aspect='auto', alpha=0.7) 
    for line in mini_court_obj.lines:
        start_point_x = mini_court_obj.drawing_key_points[line[0]*2]
        start_point_y = mini_court_obj.drawing_key_points[line[0]*2+1]
        end_point_x = mini_court_obj.drawing_key_points[line[1]*2]
        end_point_y = mini_court_obj.drawing_key_points[line[1]*2+1]
        plt.plot([start_point_x, end_point_x], [start_point_y, end_point_y], color='white', linewidth=2, linestyle='-')
    net_start_point_x = mini_court_obj.drawing_key_points[0]
    net_start_point_y = int((mini_court_obj.drawing_key_points[1] + mini_court_obj.drawing_key_points[5])/2)
    net_end_point_x = mini_court_obj.drawing_key_points[2]
    net_end_point_y = int((mini_court_obj.drawing_key_points[1] + mini_court_obj.drawing_key_points[5])/2)
    plt.plot([net_start_point_x, net_end_point_x], [net_start_point_y, net_end_point_y], color='blue', linewidth=2, linestyle='-')
    plt.title('Ball Landing Spot Heatmap on Mini Court')
    plt.xlabel('Mini Court X Coordinate (Pixels)')
    plt.ylabel('Mini Court Y Coordinate (Pixels)')
    plt.colorbar(label='Number of Shots')
    plt.gca().set_aspect('equal', adjustable='box')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'ball_landing_heatmap.png'))
    plt.show()

def plot_shot_placement_category(df_shots):
    plt.figure(figsize=(10,5))
    sns.countplot(y='placement_category', data=df_shots, order=df_shots['placement_category'].value_counts().index, palette='Set2')
    plt.title('Shot Placement Category Distribution')
    plt.xlabel('Count')
    plt.ylabel('Placement Category')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'shot_placement_category.png'))
    plt.show()

def plot_predicted_vs_actual(df_shots):
    plt.figure(figsize=(8,8))
    plt.scatter(df_shots['landing_x_mini'], df_shots['landing_y_mini'], c='green', label='Actual', alpha=0.7)
    plt.scatter(df_shots['predicted_landing_x'], df_shots['predicted_landing_y'], c='red', label='Predicted', alpha=0.7, marker='x')
    plt.title('Predicted vs. Actual Ball Landing')
    plt.xlabel('Mini Court X')
    plt.ylabel('Mini Court Y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'predicted_vs_actual.png'))
    plt.show()

def plot_shot_speed_by_placement(df_shots):
    plt.figure(figsize=(12,6))
    sns.boxplot(x='placement_category', y='ball_speed_kmh', data=df_shots)
    plt.title('Shot Speed by Placement Category')
    plt.ylabel('Ball Speed (km/h)')
    plt.xlabel('Placement Category')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'shot_speed_by_placement.png'))
    plt.show()

def plot_shot_speed_over_time(df_shots):
    plt.figure(figsize=(10,5))
    for pid, color in zip([1,2], ['blue', 'orange']):
        player_df = df_shots[df_shots['player_id'] == pid]
        plt.plot(player_df['frame_num'], player_df['ball_speed_kmh'], marker='o', label=f'Player {pid}', color=color)
    plt.title('Shot Speed Over Time')
    plt.xlabel('Frame Number')
    plt.ylabel('Ball Speed (km/h)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_GRAPHS_DIR, 'shot_speed_over_time.png'))
    plt.show()

def main():
    df_player_stats = load_data(PLAYER_STATS_DATA_FILE)
    if df_player_stats is not None:
        plot_total_shots(df_player_stats)
        plot_average_shot_speed(df_player_stats)
        plot_player_speed_over_time(df_player_stats)
        plot_average_player_speed(df_player_stats)
        
    df_shot_landings = load_data(SHOT_LANDING_DATA_FILE)
    if df_shot_landings is not None:
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        plot_shot_placement_heatmap(df_shot_landings, dummy_frame)
        plot_shot_placement_category(df_shot_landings)
        plot_predicted_vs_actual(df_shot_landings)
        plot_shot_speed_by_placement(df_shot_landings)
        plot_shot_speed_over_time(df_shot_landings)
        
    print(f"All generated graphs saved to '{OUTPUT_GRAPHS_DIR}/'")
    plt.show()

if __name__ == "__main__":
    main()