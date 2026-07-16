import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Arc
import streamlit as st
import warnings

# Suppress warnings for cleaner execution
warnings.filterwarnings("ignore")

def generate_mock_data():
    """
    Generates a realistic mock dataframe of football match events.
    Pitch coordinates assume UEFA standard: 105m (X) x 68m (Y).
    Team A attacks right (0 -> 105), Team B attacks left (105 -> 0).
    """
    events = []
    teams = ["Team A", "Team B"]
    event_types = ["Pass", "Shot", "Tackle", "Interception", "Goal"]
    
    # Weight probabilities to make it realistic
    weights = [0.75, 0.05, 0.10, 0.08, 0.02] 

    for minute in range(1, 95):
        # Generate 3 to 8 events per minute
        num_events = random.randint(3, 8)
        
        for _ in range(num_events):
            team = random.choice(teams)
            ev_type = random.choices(event_types, weights=weights)[0]
            
            # Generate coordinates biased by event type
            if team == "Team A":
                # Attacking towards X=105
                if ev_type in ["Shot", "Goal"]:
                    x = random.uniform(75, 105)
                    y = random.uniform(20, 48)
                elif ev_type in ["Tackle", "Interception"]:
                    x = random.uniform(0, 50) # Defending own half
                    y = random.uniform(0, 68)
                else:
                    x = random.uniform(10, 95)
                    y = random.uniform(0, 68)
            else:
                # Team B attacking towards X=0
                if ev_type in ["Shot", "Goal"]:
                    x = random.uniform(0, 30)
                    y = random.uniform(20, 48)
                elif ev_type in ["Tackle", "Interception"]:
                    x = random.uniform(55, 105) # Defending own half
                    y = random.uniform(0, 68)
                else:
                    x = random.uniform(10, 95)
                    y = random.uniform(0, 68)
                    
            events.append([minute, team, ev_type, round(x, 2), round(y, 2)])

    df = pd.DataFrame(events, columns=["Minute", "Team", "Event_Type", "X_Coord", "Y_Coord"])
    return df

class DataProcessor:
    """Handles parsing event logs and calculating momentum."""
    def __init__(self):
        # Weighting system for momentum algorithm
        self.event_weights = {
            "Goal": 10.0,
            "Shot": 4.0,
            "Pass": 0.5,
            "Interception": 2.0,
            "Tackle": 1.5
        }

    def calculate_momentum(self, df, window=5):
        """Calculates rolling momentum for both teams."""
        df['Weight'] = df['Event_Type'].map(self.event_weights).fillna(0)
        
        # Calculate raw scores per minute
        team_a_scores = df[df['Team'] == 'Team A'].groupby('Minute')['Weight'].sum()
        team_b_scores = df[df['Team'] == 'Team B'].groupby('Minute')['Weight'].sum()
        
        # Reindex to ensure all 90 minutes are represented
        all_minutes = pd.Index(range(1, 95), name="Minute")
        team_a_scores = team_a_scores.reindex(all_minutes, fill_value=0)
        team_b_scores = team_b_scores.reindex(all_minutes, fill_value=0)
        
        # Apply rolling average (SMA)
        team_a_rolling = team_a_scores.rolling(window=window, min_periods=1).mean()
        team_b_rolling = team_b_scores.rolling(window=window, min_periods=1).mean()
        
        # Calculate absolute momentum difference (Team A is positive, Team B is negative)
        momentum = team_a_rolling - team_b_rolling
        
        return pd.DataFrame({
            'Minute': all_minutes,
            'Momentum': momentum,
            'Team_A_Raw': team_a_rolling,
            'Team_B_Raw': team_b_rolling
        }).reset_index(drop=True)

class PitchDrawer:
    """Draws a professional football pitch using Matplotlib."""
    
    @staticmethod
    def draw(ax, pitch_color='#1c1c1c', line_color='#ffffff'):
        """Draws the pitch lines on a given matplotlib axes object."""
        ax.set_facecolor(pitch_color)
        
        # Dimensions standard UEFA
        x_max, y_max = 105, 68
        
        # Outline and center line
        ax.plot([0, x_max, x_max, 0, 0], [0, 0, y_max, y_max, 0], color=line_color, lw=2)
        ax.plot([x_max/2, x_max/2], [0, y_max], color=line_color, lw=2)
        
        # Center circle
        center_circle = plt.Circle((x_max/2, y_max/2), 9.15, color=line_color, fill=False, lw=2)
        ax.add_patch(center_circle)
        ax.plot(x_max/2, y_max/2, 'o', color=line_color, markersize=4) 
        
        # Penalty boxes
        ax.plot([0, 16.5, 16.5, 0], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2)
        ax.plot([x_max, x_max - 16.5, x_max - 16.5, x_max], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2)
        
        # 6-yard boxes
        ax.plot([0, 5.5, 5.5, 0], [y_max/2 - 9.16, y_max/2 - 9.16, y_max/2 + 9.16, y_max/2 + 9.16], color=line_color, lw=2)
        ax.plot([x_max, x_max - 5.5, x_max - 5.5, x_max], [y_max/2 - 9.16, y_max/2 - 9.16, y_max/2 + 9.16, y_max/2 + 9.16], color=line_color, lw=2)
        
        # Penalty spots
        ax.plot(11, y_max/2, 'o', color=line_color, markersize=3)
        ax.plot(x_max - 11, y_max/2, 'o', color=line_color, markersize=3)
        
        # Penalty Arcs
        left_arc = Arc((11, y_max/2), height=18.3, width=18.3, angle=0, theta1=310, theta2=50, color=line_color, lw=2)
        right_arc = Arc((x_max - 11, y_max/2), height=18.3, width=18.3, angle=0, theta1=130, theta2=230, color=line_color, lw=2)
        ax.add_patch(left_arc)
        ax.add_patch(right_arc)
        
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-5, x_max + 5)
        ax.set_ylim(-5, y_max + 5)
        
        return ax

class Visualizer:
    """Generates the advanced metrics visualizations returning Figures."""
    def __init__(self):
        self.bg_color = '#0e1117' # Streamlit dark mode background
        self.text_color = '#e0e0e0'
        self.team_a_color = '#00e5ff' 
        self.team_b_color = '#ff007f' 
        
    def plot_momentum(self, momentum_df):
        fig, ax = plt.subplots(figsize=(14, 5), facecolor=self.bg_color)
        ax.set_facecolor(self.bg_color)
        
        minutes = momentum_df['Minute']
        momentum = momentum_df['Momentum']
        
        ax.fill_between(minutes, momentum, 0, where=(momentum > 0), interpolate=True, color=self.team_a_color, alpha=0.8, label="Team A Control")
        ax.fill_between(minutes, momentum, 0, where=(momentum <= 0), interpolate=True, color=self.team_b_color, alpha=0.8, label="Team B Control")
        
        ax.set_title("Match Momentum Timeline", color=self.text_color, fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel("Minute", color=self.text_color, fontsize=12)
        ax.set_ylabel("Momentum Score", color=self.text_color, fontsize=12)
        ax.tick_params(colors=self.text_color)
        
        ax.axvline(x=45, color='#ffffff', linestyle='--', alpha=0.5)
        ax.text(45.5, ax.get_ylim()[1]*0.8, 'HT', color='#ffffff', alpha=0.8)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color(self.text_color)
        ax.spines['left'].set_color(self.text_color)
        
        legend = ax.legend(facecolor=self.bg_color, edgecolor=self.bg_color, loc="upper right")
        for text in legend.get_texts():
            text.set_color(self.text_color)

        plt.tight_layout()
        return fig
        
    def plot_defensive_heatmap(self, df):
        fig, ax = plt.subplots(figsize=(12, 8), facecolor=self.bg_color)
        
        PitchDrawer.draw(ax, pitch_color=self.bg_color, line_color='#444444')
        
        def_actions = df[df['Event_Type'].isin(['Tackle', 'Interception'])]
        team_a_def = def_actions[def_actions['Team'] == 'Team A']
        team_b_def = def_actions[def_actions['Team'] == 'Team B']
        
        if not team_a_def.empty:
            sns.kdeplot(x=team_a_def['X_Coord'], y=team_a_def['Y_Coord'], fill=True, cmap="mako", alpha=0.6, levels=8, ax=ax, thresh=0.05)
            ax.scatter(team_a_def['X_Coord'], team_a_def['Y_Coord'], c=self.team_a_color, s=20, edgecolor='white', alpha=0.8, label="Team A Actions", zorder=3)
            
        if not team_b_def.empty:
            sns.kdeplot(x=team_b_def['X_Coord'], y=team_b_def['Y_Coord'], fill=True, cmap="flare", alpha=0.6, levels=8, ax=ax, thresh=0.05)
            ax.scatter(team_b_def['X_Coord'], team_b_def['Y_Coord'], c=self.team_b_color, s=20, edgecolor='white', alpha=0.8, label="Team B Actions", zorder=3)

        ax.set_title("Defensive Vulnerability & Action Heatmap", color=self.text_color, fontsize=16, fontweight='bold', pad=15)
        
        legend = ax.legend(facecolor=self.bg_color, edgecolor=self.bg_color, loc="upper right")
        for text in legend.get_texts():
            text.set_color(self.text_color)
            
        return fig

def main():
    st.set_page_config(page_title="Pitch Vision Analytics", page_icon="⚽", layout="wide")
    
    st.title("⚽ Pitch-Vision Analytics Pipeline")
    st.markdown("Professional grade spatial and momentum mapping. Upload your match logs or run the demo below.")
    
    # Sidebar for controls
    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload Match CSV", type=["csv"])
        use_demo = st.button("Run Demo Dataset", type="primary")
        
        st.markdown("---")
        st.markdown("**Expected CSV format:**\nColumns: `Minute`, `Team`, `Event_Type`, `X_Coord`, `Y_Coord`")
        
    df = None
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif use_demo:
        with st.spinner("Generating 90 minutes of mock match data..."):
            df = generate_mock_data()
            
    if df is not None:
        processor = DataProcessor()
        visualizer = Visualizer()
        
        # Data Preview
        with st.expander("View Raw Match Data"):
            st.dataframe(df, use_container_width=True)
            
        # Processing
        with st.spinner("Calculating Momentum and Spatial Data..."):
            momentum_df = processor.calculate_momentum(df)
            
            st.markdown("### Match Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            team_a_events = len(df[df['Team'] == 'Team A'])
            team_b_events = len(df[df['Team'] == 'Team B'])
            team_a_def = len(df[(df['Team'] == 'Team A') & (df['Event_Type'].isin(['Tackle', 'Interception']))])
            team_b_def = len(df[(df['Team'] == 'Team B') & (df['Event_Type'].isin(['Tackle', 'Interception']))])
            
            col1.metric("Team A Total Events", team_a_events)
            col2.metric("Team B Total Events", team_b_events)
            col3.metric("Team A Def. Actions", team_a_def)
            col4.metric("Team B Def. Actions", team_b_def)
            
            st.markdown("---")
            
            st.markdown("### Match Momentum Timeline")
            fig_momentum = visualizer.plot_momentum(momentum_df)
            st.pyplot(fig_momentum)
            
            st.markdown("### Spatial Defensive Heatmap")
            st.markdown("Kernel Density Estimation (KDE) highlights areas where defenses were overworked.")
            fig_heatmap = visualizer.plot_defensive_heatmap(df)
            st.pyplot(fig_heatmap)

if __name__ == "__main__":
    main()