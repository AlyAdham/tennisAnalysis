from sklearn.linear_model import LinearRegression
import numpy as np

def predict_ball_landing(ball_positions, mini_court_height):
    """
    Predicts the (x, y) landing position of the ball using linear regression.
    ball_positions: list of (frame_num, (x, y)) tuples, most recent last.
    mini_court_height: y value at which to predict landing (e.g., bottom or top of court).
    Returns: (predicted_x, predicted_y)
    """
    if len(ball_positions) < 3:
        return None  # Not enough data

    frames = np.array([f for f, pos in ball_positions]).reshape(-1, 1)
    xs = np.array([pos[0] for f, pos in ball_positions])
    ys = np.array([pos[1] for f, pos in ball_positions])

    # Fit linear regression for x and y as a function of frame
    model_x = LinearRegression().fit(frames, xs)
    model_y = LinearRegression().fit(frames, ys)

    # Predict when the ball will reach the baseline (mini_court_height)
    # y = m*frame + b => frame = (y_target - b) / m
    m_y = model_y.coef_[0]
    b_y = model_y.intercept_
    if m_y == 0:
        return None  # Avoid division by zero

    predicted_frame = int((mini_court_height - b_y) / m_y)
    predicted_x = model_x.predict(np.array([[predicted_frame]]))[0]
    predicted_y = mini_court_height

    return (predicted_x, predicted_y)