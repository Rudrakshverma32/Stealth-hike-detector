import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Arc
import networkx as nx
import streamlit as st
import warnings

# Suppress warnings for cleaner execution
warnings.filterwarnings("ignore")

# ==========================================
# 1. ADVANCED MOCK DATA GENERATOR
# ==========================================
def generate_mock_data():
    """
    Generates a highly detailed mock dataframe of football match events,
    including player IDs and pass recipients for network analysis.
    """
    events = []
    teams = ["Team A", "Team B"]
    event_types = ["Pass", "Shot", "Tackle", "Interception", "Goal", "Carry"]
    weights = [0.65, 0.05, 0.08, 0.07, 0.02, 0.13] 
    
    # Mock Squads (1-11 for Team A, 12-22 for Team B)
    team_a_players = list(range(1, 12))
    team_b_players = list(range(12, 23))

    for minute in range(1, 95):
        num_events = random.randint(4, 10)
        
        for _ in range(num_events):
            team = random.choice(teams)
            ev_type = random.choices(event_types, weights=weights)[0]
            player_id = random.choice(team_a_players if team == "Team A" else team_b_players)
            recipient_id = None
            end_x, end_y = None, None
            
            # Base generation logic for coordinates based on event type
            if team == "Team A": # Attacking X=105
                if ev_type in ["Shot", "Goal"]:
                    x, y = random.uniform(75, 105), random.uniform(20, 48)
                elif ev_type in ["Tackle", "Interception"]:
                    x, y = random.uniform(0, 50), random.uniform(0, 68)
                else:
                    x, y = random.uniform(5, 95), random.uniform(5, 63)
            else: # Attacking X=0
                if ev_type in ["Shot", "Goal"]:
                    x, y = random.uniform(0, 30), random.uniform(20, 48)
                elif ev_type in ["Tackle", "Interception"]:
                    x, y = random.uniform(55, 105), random.uniform(0, 68)
                else:
                    x, y = random.uniform(10, 100), random.uniform(5, 63)
            
            # If it's a pass or carry, generate an end coordinate
            if ev_type in ["Pass", "Carry"]:
                recipient_id = random.choice([p for p in (team_a_players if team == "Team A" else team_b_players) if p != player_id]) if ev_type == "Pass" else player_id
                
                # Passes generally move forward (with some randomness)
                direction = 1 if team == "Team A" else -1
                end_x = x + (random.uniform(-10, 30) * direction)
                end_y = y + random.uniform(-20, 20)
                
                # Clamp coordinates to pitch boundaries
                end_x = max(0, min(105, end_x))
                end_y = max(0, min(68, end_y))
                    
            events.append([minute, team, player_id, ev_type, round(x, 2), round(y, 2), end_x, end_y, recipient_id])

    df = pd.DataFrame(events, columns=["Minute", "Team", "Player_ID", "Event_Type", "X", "Y", "End_X", "End_Y", "Recipient_ID"])
    return df

def generate_historical_wc_data():
    """
    Generates a mock dataset representing historical FIFA World Cup matches.
    """
    years = [1930, 1934, 1938, 1950, 1954, 1958, 1962, 1966, 1970, 1974, 1978, 1982, 1986, 1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022]
    teams = ["Brazil", "Germany", "Italy", "Argentina", "France", "Uruguay", "England", "Spain", "Netherlands", "Croatia"]
    stages = ["Group Stage", "Round of 16", "Quarter-Final", "Semi-Final", "Final"]
    
    historical_matches = []
    
    for year in years:
        # Simulate roughly 4-10 matches per year for our mock dataset
        num_matches = random.randint(4, 10)
        for _ in range(num_matches):
            home_team = random.choice(teams)
            away_team = random.choice([t for t in teams if t != home_team])
            home_goals = np.random.poisson(1.5) # Poisson distribution for realistic football scores
            away_goals = np.random.poisson(1.2)
            stage = random.choices(stages, weights=[0.6, 0.15, 0.1, 0.1, 0.05])[0]
            attendance = random.randint(30000, 90000)
            
            historical_matches.append([
                year, stage, home_team, away_team, home_goals, away_goals, attendance
            ])
            
    df = pd.DataFrame(historical_matches, columns=["Year", "Stage", "Home Team", "Away Team", "Home Goals", "Away Goals", "Attendance"])
    df['Total Goals'] = df['Home Goals'] + df['Away Goals']
    return df

# ==========================================
# 2. ANALYTICS ENGINES
# ==========================================
class AdvancedAnalytics:
    def __init__(self):
        # A highly simplified Expected Threat (xT) grid (12x8 grid over 105x68 pitch)
        # Higher values near the opponent's goal.
        self.xt_grid = np.array([
            [0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.06, 0.08, 0.12, 0.15],
            [0.01, 0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12, 0.18, 0.25],
            [0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12, 0.18, 0.25, 0.35],
            [0.01, 0.02, 0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.15, 0.20, 0.30, 0.40],
            [0.01, 0.02, 0.02, 0.03, 0.04, 0.06, 0.08, 0.11, 0.15, 0.20, 0.30, 0.40],
            [0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.07, 0.09, 0.12, 0.18, 0.25, 0.35],
            [0.01, 0.01, 0.02, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.12, 0.18, 0.25],
            [0.01, 0.01, 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.06, 0.08, 0.12, 0.15]
        ])

    def get_xt_value(self, x, y, team):
        """Maps an X,Y coordinate to our 12x8 xT grid."""
        # Flip coordinates for Team B so they are always attacking left to right for the math
        if team == 'Team B':
            x = 105 - x
            y = 68 - y
            
        col = min(int((x / 105) * 12), 11)
        row = min(int((y / 68) * 8), 7)
        return self.xt_grid[row][col]

    def calculate_xt_added(self, df):
        """Calculates the xT added by passes and carries."""
        passes = df[df['Event_Type'].isin(['Pass', 'Carry'])].copy()
        
        # Calculate start and end xT
        passes['start_xt'] = passes.apply(lambda row: self.get_xt_value(row['X'], row['Y'], row['Team']), axis=1)
        passes['end_xt'] = passes.apply(lambda row: self.get_xt_value(row['End_X'], row['End_Y'], row['Team']), axis=1)
        
        # Threat added is the difference
        passes['xT_added'] = passes['end_xt'] - passes['start_xt']
        return passes

class HistoricalVisualizer:
    def __init__(self):
        self.bg = '#0e1117'
        self.text = '#e0e0e0'
        
    def plot_goals_over_time(self, df):
        """Plots average goals per match over different World Cup years."""
        fig, ax = plt.subplots(figsize=(12, 5), facecolor=self.bg)
        ax.set_facecolor(self.bg)
        
        # Calculate average goals per year
        avg_goals = df.groupby('Year')['Total Goals'].mean().reset_index()
        
        # Plot styling
        ax.plot(avg_goals['Year'], avg_goals['Total Goals'], color='#00e5ff', marker='o', linewidth=2, markersize=8)
        ax.fill_between(avg_goals['Year'], avg_goals['Total Goals'], color='#00e5ff', alpha=0.2)
        
        ax.set_title("Average Goals per Match Over Time", color=self.text, pad=15, fontsize=14)
        ax.set_xlabel("World Cup Year", color=self.text)
        ax.set_ylabel("Avg Total Goals", color=self.text)
        ax.tick_params(colors=self.text)
        
        # Clean up borders
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color(self.text)
        ax.spines['left'].set_color(self.text)
        ax.grid(color='#2a2a2a', linestyle='--', alpha=0.5)
        
        return fig

# ==========================================
# 3. VISUALIZATION ENGINE
# ==========================================
class PitchDrawer:
    @staticmethod
    def draw(ax, pitch_color='#11151c', line_color='#4a4a4a'):
        ax.set_facecolor(pitch_color)
        x_max, y_max = 105, 68
        
        # Pitch Outline
        ax.plot([0, x_max, x_max, 0, 0], [0, 0, y_max, y_max, 0], color=line_color, lw=2, zorder=1)
        ax.plot([x_max/2, x_max/2], [0, y_max], color=line_color, lw=2, zorder=1)
        
        # Circles & Arcs
        center_circle = plt.Circle((x_max/2, y_max/2), 9.15, color=line_color, fill=False, lw=2, zorder=1)
        ax.add_patch(center_circle)
        ax.plot(x_max/2, y_max/2, 'o', color=line_color, markersize=3, zorder=1) 
        
        # Boxes
        ax.plot([0, 16.5, 16.5, 0], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2, zorder=1)
        ax.plot([x_max, x_max - 16.5, x_max - 16.5, x_max], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2, zorder=1)
        
        # Strip axes
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-5, x_max + 5)
        ax.set_ylim(-5, y_max + 5)
        return ax

class Visualizer:
    def __init__(self):
        self.bg = '#0e1117'
        self.text = '#e0e0e0'
        self.colors = {'Team A': '#00e5ff', 'Team B': '#ff007f'}
        
    def plot_passing_network(self, df, team):
        """Generates a graph theory Passing Network."""
        fig, ax = plt.subplots(figsize=(10, 7), facecolor=self.bg)
        PitchDrawer.draw(ax, pitch_color=self.bg)
        
        team_passes = df[(df['Team'] == team) & (df['Event_Type'] == 'Pass')].copy()
        
        # Calculate average position of each player
        avg_positions = team_passes.groupby('Player_ID').agg({'X': 'mean', 'Y': 'mean'}).reset_index()
        
        # Count passes between players
        pass_counts = team_passes.groupby(['Player_ID', 'Recipient_ID']).size().reset_index(name='count')
        
        # Create Graph
        G = nx.DiGraph()
        
        # Add Nodes (Players)
        node_sizes = []
        for idx, row in avg_positions.iterrows():
            G.add_node(row['Player_ID'], pos=(row['X'], row['Y']))
            # Node size based on total passes involved in
            total_inv = len(team_passes[(team_passes['Player_ID'] == row['Player_ID']) | (team_passes['Recipient_ID'] == row['Player_ID'])])
            node_sizes.append(total_inv * 10) 

        # Add Edges (Passes)
        for idx, row in pass_counts.iterrows():
            if row['count'] > 2: # Only show significant connections
                G.add_edge(row['Player_ID'], row['Recipient_ID'], weight=row['count'])

        pos = nx.get_node_attributes(G, 'pos')
        
        # Draw the network
        edges = G.edges()
        weights = [G[u][v]['weight'] * 0.5 for u,v in edges]
        
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color=self.colors[team], node_size=node_sizes, edgecolors='white', linewidths=2)
        nx.draw_networkx_edges(G, pos, ax=ax, width=weights, edge_color=self.colors[team], alpha=0.4, arrows=True, connectionstyle="arc3,rad=0.1")
        nx.draw_networkx_labels(G, pos, ax=ax, font_size=10, font_color='black', font_weight='bold')
        
        ax.set_title(f"{team} Passing Network (Nodes = Avg Pos, Lines = Pass Volume)", color=self.text, pad=15)
        return fig

# ==========================================
# 4. STREAMLIT APP
# ==========================================
def main():
    st.set_page_config(page_title="Pro Pitch Analytics", page_icon="📈", layout="wide")
    
    # Custom CSS to make metric cards look like a SaaS app
    st.markdown("""
        <style>
        div[data-testid="stMetricValue"] { font-size: 2rem; color: #00e5ff; }
        </style>
    """, unsafe_allow_html=True)
    
    st.title("⚽ Advanced Pitch-Vision Analytics")
    st.markdown("Professional-grade spatial tracking, passing networks, and Expected Threat (xT) modeling.")
    
    # Sidebar
    with st.sidebar:
        st.header("Upload Match Data")
        use_demo = st.button("Generate Demo Match", type="primary", use_container_width=True)
        st.markdown("---")
        st.markdown("### Powered by:")
        st.markdown("- NetworkX (Graph Theory)\n- SciKit-Learn (KDE)\n- Streamlit (UI)")
        
    # App State
    if 'match_data' not in st.session_state:
        st.session_state.match_data = None
    if 'historical_data' not in st.session_state:
        st.session_state.historical_data = None

    if use_demo:
        with st.spinner("Simulating 90 minutes of complex event data..."):
            st.session_state.match_data = generate_mock_data()
            st.session_state.historical_data = generate_historical_wc_data()

    # Main Dashboard
    if st.session_state.match_data is not None:
        df = st.session_state.match_data
        hist_df = st.session_state.historical_data
        analytics = AdvancedAnalytics()
        viz = Visualizer()
        hist_viz = HistoricalVisualizer()
        
        # Process Advanced Metrics
        xt_df = analytics.calculate_xt_added(df)
        
        # TOP ROW: METRICS
        st.subheader("Match Summary Dashboard")
        m1, m2, m3, m4 = st.columns(4)
        
        tA_xt = xt_df[(xt_df['Team'] == 'Team A') & (xt_df['xT_added'] > 0)]['xT_added'].sum()
        tB_xt = xt_df[(xt_df['Team'] == 'Team B') & (xt_df['xT_added'] > 0)]['xT_added'].sum()
        
        m1.metric("Team A Total Events", len(df[df['Team'] == 'Team A']))
        m2.metric("Team B Total Events", len(df[df['Team'] == 'Team B']))
        m3.metric("Team A Expected Threat (xT)", f"{tA_xt:.2f}", help="Total scoring threat added through progressive passes and carries.")
        m4.metric("Team B Expected Threat (xT)", f"{tB_xt:.2f}")

        st.markdown("---")
        
        # TABS FOR ADVANCED VIEWS
        tab1, tab2, tab3, tab4 = st.tabs(["🌐 Passing Networks", "🔥 Defensive Heatmaps", "📊 Raw Data Log", "🏆 Historical WC Data"])
        
        with tab1:
            st.markdown("### Passing Networks (Graph Theory)")
            st.markdown("Analyzes team cohesion. Nodes indicate average player position. Edge thickness indicates pass volume.")
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(viz.plot_passing_network(df, "Team A"))
            with c2:
                st.pyplot(viz.plot_passing_network(df, "Team B"))
                
        with tab2:
            st.markdown("### Defensive Action Zones (KDE)")
            st.markdown("Highlights where a team was forced to make tackles and interceptions.")
            fig, ax = plt.subplots(figsize=(12, 6), facecolor='#0e1117')
            PitchDrawer.draw(ax, pitch_color='#0e1117')
            
            def_actions = df[df['Event_Type'].isin(['Tackle', 'Interception'])]
            team_a_def = def_actions[def_actions['Team'] == 'Team A']
            team_b_def = def_actions[def_actions['Team'] == 'Team B']
            
            if not team_a_def.empty:
                sns.kdeplot(x=team_a_def['X'], y=team_a_def['Y'], fill=True, cmap="mako", alpha=0.5, levels=5, ax=ax, thresh=0.1)
                ax.scatter(team_a_def['X'], team_a_def['Y'], c='#00e5ff', s=10, alpha=0.8, label="Team A Defending")
            if not team_b_def.empty:
                sns.kdeplot(x=team_b_def['X'], y=team_b_def['Y'], fill=True, cmap="flare", alpha=0.5, levels=5, ax=ax, thresh=0.1)
                ax.scatter(team_b_def['X'], team_b_def['Y'], c='#ff007f', s=10, alpha=0.8, label="Team B Defending")
                
            ax.legend(facecolor='#0e1117', labelcolor='white')
            st.pyplot(fig)
            
        with tab3:
            st.dataframe(xt_df.sort_values('Minute'), use_container_width=True)
            
        with tab4:
            st.markdown("### 🏆 FIFA World Cup Historical Analysis")
            st.markdown("Explore historical match data and goal-scoring trends across different World Cup tournaments.")
            
            hc1, hc2 = st.columns([2, 1])
            
            with hc1:
                st.pyplot(hist_viz.plot_goals_over_time(hist_df))
                
            with hc2:
                st.markdown("#### Top Scoring Matches")
                # Filter for highest scoring games
                top_scoring = hist_df.sort_values('Total Goals', ascending=False).head(5)
                for _, row in top_scoring.iterrows():
                    st.info(f"**{row['Year']} ({row['Stage']})**\n\n{row['Home Team']} **{row['Home Goals']} - {row['Away Goals']}** {row['Away Team']}")

            st.markdown("#### Complete Historical Match Log")
            # Provide filtering options for the dataframe
            selected_team = st.selectbox("Filter by Team:", ["All"] + sorted(hist_df['Home Team'].unique().tolist()))
            
            if selected_team == "All":
                st.dataframe(hist_df.sort_values(by=['Year', 'Stage'], ascending=[False, True]), use_container_width=True)
            else:
                filtered_df = hist_df[(hist_df['Home Team'] == selected_team) | (hist_df['Away Team'] == selected_team)]
                st.dataframe(filtered_df.sort_values(by=['Year', 'Stage'], ascending=[False, True]), use_container_width=True)

if __name__ == "__main__":
    main()