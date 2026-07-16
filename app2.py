import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Arc, Rectangle
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich.theme import Theme
from rich import print as rprint
import warnings

# Suppress seaborn/matplotlib warnings for cleaner CLI output
warnings.filterwarnings("ignore")

# Set up a custom theme for our Rich UI
custom_theme = Theme({
    "info": "cyan",
    "warning": "yellow",
    "danger": "bold red",
    "success": "bold green",
    "team_a": "bold bright_cyan",
    "team_b": "bold bright_magenta"
})
console = Console(theme=custom_theme)

# ==========================================
# 1. MOCK DATA GENERATOR
# ==========================================

def generate_mock_data(filepath="match_data.csv"):
    """
    Generates a realistic mock CSV of football match events if one doesn't exist.
    Pitch coordinates assume UEFA standard: 105m (X) x 68m (Y).
    Team A attacks right (0 -> 105), Team B attacks left (105 -> 0).
    """
    if os.path.exists(filepath):
        return filepath
        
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
    df.to_csv(filepath, index=False)
    return filepath


# ==========================================
# 2. DATA PROCESSOR
# ==========================================

class DataProcessor:
    """Handles parsing event logs and calculating momentum."""
    
    def __init__(self, filepath):
        self.filepath = filepath
        # Weighting system for momentum algorithm
        self.event_weights = {
            "Goal": 10.0,
            "Shot": 4.0,
            "Pass": 0.5,
            "Interception": 2.0,
            "Tackle": 1.5
        }
        
    def load_data(self):
        try:
            return pd.read_csv(self.filepath)
        except Exception as e:
            console.print(f"[danger]Error loading {self.filepath}: {e}[/danger]")
            return None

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


# ==========================================
# 3. PITCH DRAWER
# ==========================================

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
        ax.plot(x_max/2, y_max/2, 'o', color=line_color, markersize=4) # Center spot
        
        # Penalty boxes
        # Left
        ax.plot([0, 16.5, 16.5, 0], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2)
        # Right
        ax.plot([x_max, x_max - 16.5, x_max - 16.5, x_max], [y_max/2 - 20.15, y_max/2 - 20.15, y_max/2 + 20.15, y_max/2 + 20.15], color=line_color, lw=2)
        
        # 6-yard boxes
        # Left
        ax.plot([0, 5.5, 5.5, 0], [y_max/2 - 9.16, y_max/2 - 9.16, y_max/2 + 9.16, y_max/2 + 9.16], color=line_color, lw=2)
        # Right
        ax.plot([x_max, x_max - 5.5, x_max - 5.5, x_max], [y_max/2 - 9.16, y_max/2 - 9.16, y_max/2 + 9.16, y_max/2 + 9.16], color=line_color, lw=2)
        
        # Penalty spots
        ax.plot(11, y_max/2, 'o', color=line_color, markersize=3)
        ax.plot(x_max - 11, y_max/2, 'o', color=line_color, markersize=3)
        
        # Penalty Arcs
        left_arc = Arc((11, y_max/2), height=18.3, width=18.3, angle=0, theta1=310, theta2=50, color=line_color, lw=2)
        right_arc = Arc((x_max - 11, y_max/2), height=18.3, width=18.3, angle=0, theta1=130, theta2=230, color=line_color, lw=2)
        ax.add_patch(left_arc)
        ax.add_patch(right_arc)
        
        # Strip axes formatting
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-5, x_max + 5)
        ax.set_ylim(-5, y_max + 5)
        
        return ax


# ==========================================
# 4. VISUALIZER
# ==========================================

class Visualizer:
    """Generates the advanced metrics visualizations."""
    
    def __init__(self, output_dir="output"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Design tokens
        self.bg_color = '#121212'
        self.text_color = '#e0e0e0'
        self.team_a_color = '#00e5ff' # Cyan
        self.team_b_color = '#ff007f' # Magenta
        
    def plot_momentum(self, momentum_df):
        """Plots the rolling momentum timeline."""
        fig, ax = plt.subplots(figsize=(14, 6), facecolor=self.bg_color)
        ax.set_facecolor(self.bg_color)
        
        minutes = momentum_df['Minute']
        momentum = momentum_df['Momentum']
        
        # Fill positive (Team A) and negative (Team B)
        ax.fill_between(minutes, momentum, 0, where=(momentum > 0), interpolate=True, color=self.team_a_color, alpha=0.8, label="Team A Control")
        ax.fill_between(minutes, momentum, 0, where=(momentum <= 0), interpolate=True, color=self.team_b_color, alpha=0.8, label="Team B Control")
        
        # Styling
        ax.set_title("Match Momentum Timeline", color=self.text_color, fontsize=18, fontweight='bold', pad=20)
        ax.set_xlabel("Minute", color=self.text_color, fontsize=12)
        ax.set_ylabel("Momentum Score", color=self.text_color, fontsize=12)
        ax.tick_params(colors=self.text_color)
        
        # Add half-time line
        ax.axvline(x=45, color='#ffffff', linestyle='--', alpha=0.5)
        ax.text(45.5, ax.get_ylim()[1]*0.9, 'HT', color='#ffffff', alpha=0.8)
        
        # Clean up borders
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_color(self.text_color)
        ax.spines['left'].set_color(self.text_color)
        
        legend = ax.legend(facecolor=self.bg_color, edgecolor=self.bg_color, loc="upper right")
        for text in legend.get_texts():
            text.set_color(self.text_color)

        plt.tight_layout()
        out_path = os.path.join(self.output_dir, "momentum_timeline.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        return out_path
        
    def plot_defensive_heatmap(self, df):
        """Plots a spatial density heatmap for defensive actions using Kernel Density Estimation."""
        fig, ax = plt.subplots(figsize=(12, 8), facecolor=self.bg_color)
        
        # Draw the pitch
        PitchDrawer.draw(ax, pitch_color=self.bg_color, line_color='#444444')
        
        # Filter defensive actions
        def_actions = df[df['Event_Type'].isin(['Tackle', 'Interception'])]
        team_a_def = def_actions[def_actions['Team'] == 'Team A']
        team_b_def = def_actions[def_actions['Team'] == 'Team B']
        
        # Plot Team A density (Defending left side generally)
        if not team_a_def.empty:
            sns.kdeplot(
                x=team_a_def['X_Coord'], 
                y=team_a_def['Y_Coord'],
                fill=True, 
                cmap="mako", 
                alpha=0.6,
                levels=8,
                ax=ax,
                thresh=0.05
            )
            # Plot actual points
            ax.scatter(team_a_def['X_Coord'], team_a_def['Y_Coord'], c=self.team_a_color, s=20, edgecolor='white', alpha=0.8, label="Team A Actions", zorder=3)
            
        # Plot Team B density
        if not team_b_def.empty:
            sns.kdeplot(
                x=team_b_def['X_Coord'], 
                y=team_b_def['Y_Coord'],
                fill=True, 
                cmap="flare", 
                alpha=0.6,
                levels=8,
                ax=ax,
                thresh=0.05
            )
            ax.scatter(team_b_def['X_Coord'], team_b_def['Y_Coord'], c=self.team_b_color, s=20, edgecolor='white', alpha=0.8, label="Team B Actions", zorder=3)

        ax.set_title("Defensive Vulnerability & Action Heatmap", color=self.text_color, fontsize=18, fontweight='bold', pad=20)
        
        legend = ax.legend(facecolor=self.bg_color, edgecolor=self.bg_color, loc="upper right")
        for text in legend.get_texts():
            text.set_color(self.text_color)
            
        out_path = os.path.join(self.output_dir, "defensive_heatmap.png")
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        return out_path


# ==========================================
# 5. CLI ENTRY POINT
# ==========================================

def main():
    os.system('cls' if os.name == 'nt' else 'clear')
    
    console.print(Panel(
        "[bold white]⚽ Pitch-Vision Analytics Pipeline[/bold white]\n[dim]Professional grade spatial and momentum mapping[/dim]", 
        border_style="blue",
        expand=False
    ))
    
    filepath = "match_data.csv"
    
    # Run the pipeline with Rich progress tracking
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        console=console,
        transient=True,
    ) as progress:
        
        # Step 1: Data Ingestion
        task1 = progress.add_task("[info]Ingesting Match Logs...", total=100)
        filepath = generate_mock_data(filepath)
        processor = DataProcessor(filepath)
        df = processor.load_data()
        progress.update(task1, advance=100)
        
        if df is None: return
        
        # Step 2: Momentum Processing
        task2 = progress.add_task("[warning]Calculating Rolling Momentum...", total=100)
        momentum_df = processor.calculate_momentum(df)
        progress.update(task2, advance=100)
        
        # Step 3: Visualization & Spatial Heatmaps
        task3 = progress.add_task("[success]Generating KDE Spatial Heatmaps & Plots...", total=100)
        visualizer = Visualizer(output_dir="output")
        mom_path = visualizer.plot_momentum(momentum_df)
        heat_path = visualizer.plot_defensive_heatmap(df)
        progress.update(task3, advance=100)
        
    # Generate Output Summary Table
    console.print("\n[success]✔ Pipeline Execution Complete![/success]\n")
    
    table = Table(show_header=True, header_style="bold blue", expand=True)
    table.add_column("Metric", style="dim")
    table.add_column("Team A", style="team_a", justify="center")
    table.add_column("Team B", style="team_b", justify="center")
    
    team_a_events = len(df[df['Team'] == 'Team A'])
    team_b_events = len(df[df['Team'] == 'Team B'])
    team_a_def = len(df[(df['Team'] == 'Team A') & (df['Event_Type'].isin(['Tackle', 'Interception']))])
    team_b_def = len(df[(df['Team'] == 'Team B') & (df['Event_Type'].isin(['Tackle', 'Interception']))])
    
    table.add_row("Total Events Logged", str(team_a_events), str(team_b_events))
    table.add_row("Defensive Actions (Heatmap)", str(team_a_def), str(team_b_def))
    table.add_row("Avg Momentum Score", f"{momentum_df['Team_A_Raw'].mean():.2f}", f"{momentum_df['Team_B_Raw'].mean():.2f}")
    
    console.print(table)
    
    console.print(f"\n[bold white]📂 Generated Assets Saved To:[/bold white]")
    console.print(f" 📈 Momentum Graph:  [cyan]{mom_path}[/cyan]")
    console.print(f" 🗺️ Spatial Heatmap: [magenta]{heat_path}[/magenta]")
    console.print("\n[dim]Open the 'output' folder in your directory to view the generated images.[/dim]\n")


if __name__ == "__main__":
    main()