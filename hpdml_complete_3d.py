from manim import *
import numpy as np
import os

class HPDMLComplete3D(ThreeDScene):
    def construct(self):
        # Set camera for 3D view
        self.set_camera_orientation(phi=65 * DEGREES, theta=-45 * DEGREES, distance=10)
        
        # ============================================================
        # TITLE
        # ============================================================
        title = Text("HPDML Model", font_size=60, color=BLUE, weight=BOLD)
        subtitle = Text("Hybrid Predictive Dynamic Machine Learning", font_size=32, color=WHITE)
        subtitle.next_to(title, DOWN)
        
        self.play(Write(title), run_time=2)
        self.play(Write(subtitle), run_time=1.5)
        self.wait(1)
        self.play(FadeOut(title), FadeOut(subtitle))
        
        # ============================================================
        # PHASE 1: DATA PREPROCESSING
        # ============================================================
        self.show_phase("PHASE 1: Data Preprocessing", "The Foundation")
        self.show_data_preprocessing()
        
        # ============================================================
        # PHASE 2: SEQUENCING & STRUCTURE
        # ============================================================
        self.show_phase("PHASE 2: Sequencing & Structure", "Data Formatting")
        self.show_sequencing_structure()
        
        # ============================================================
        # PHASE 3: PARALLEL FEATURE EXTRACTION
        # ============================================================
        self.show_phase("PHASE 3: Parallel Feature Extraction", "The Models")
        self.show_parallel_extraction()
        
        # ============================================================
        # PHASE 4: FUSION PROCESSING
        # ============================================================
        self.show_phase("PHASE 4: Fusion Processing", "Combining Intelligence")
        self.show_fusion_processing()
        
        # ============================================================
        # PHASE 5: Q-LEARNING AGENT
        # ============================================================
        self.show_phase("PHASE 5: Q-Learning Agent", "Decision Making")
        self.show_qlearning_agent()
        
        # ============================================================
        # PHASE 6: ACTION & REWARD SYSTEM
        # ============================================================
        self.show_phase("PHASE 6: Action & Reward System", "Environment Feedback")
        self.show_reward_system()
        
        # ============================================================
        # PHASE 7: TRAINING MECHANISMS
        # ============================================================
        self.show_phase("PHASE 7: Training Mechanisms", "The Learning Loop")
        self.show_training_mechanisms()
        
        # ============================================================
        # PHASE 8: MODEL UPDATE & RESULTS
        # ============================================================
        self.show_phase("PHASE 8: Model Update", "Continuous Improvement")
        self.show_results()
        
        # ============================================================
        # FINAL SUMMARY
        # ============================================================
        self.show_final_summary()

    def show_phase(self, phase_title, subtitle_text):
        title = Text(phase_title, font_size=40, color=YELLOW)
        subtitle = Text(subtitle_text, font_size=28, color=WHITE)
        subtitle.next_to(title, DOWN)
        phase_group = VGroup(title, subtitle)
        phase_group.move_to(UP * 3.5)
        
        border = Rectangle(width=12, height=2.5, color=YELLOW, stroke_width=3)
        border.move_to(phase_group.get_center())
        
        self.play(FadeIn(border), Write(title), Write(subtitle), run_time=2)
        self.wait(0.5)
        self.play(FadeOut(border), FadeOut(title), FadeOut(subtitle))

    def show_data_preprocessing(self):
        title = Text("Data Preprocessing", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        raw_data = Cube(side_length=1.5, fill_opacity=0.8, fill_color=BLUE_E)
        raw_data.move_to(LEFT * 5 + UP * 0.5)
        raw_label = Text("Raw Data", font_size=20, color=WHITE)
        raw_label.next_to(raw_data, DOWN)
        self.play(FadeIn(raw_data), Write(raw_label))
        
        steps = ["Cleaning", "Feature Eng", "Encoding", "Normalization"]
        colors_list = [GREEN_E, GREEN_D, GREEN_C, GREEN_B]
        boxes = VGroup()
        labels = VGroup()
        
        for i, (step, color) in enumerate(zip(steps, colors_list)):
            box = Rectangle(width=2.5, height=1.2, fill_opacity=0.8, fill_color=color, stroke_color=WHITE)
            box.move_to(LEFT * 1.5 + i * 3)
            text = Text(step, font_size=22, color=WHITE)
            text.move_to(box.get_center())
            boxes.add(box)
            labels.add(text)
            
            self.play(FadeIn(box), Write(text), run_time=0.5)
            
            if i < 3:
                arrow = Arrow(box.get_right() + RIGHT * 0.1, box.get_right() + RIGHT * 0.8, color=WHITE)
                self.play(Create(arrow), run_time=0.3)
        
        clean_data = Cube(side_length=1.5, fill_opacity=0.8, fill_color=GREEN)
        clean_data.move_to(RIGHT * 5 + UP * 0.5)
        clean_label = Text("Clean Data", font_size=20, color=WHITE)
        clean_label.next_to(clean_data, DOWN)
        self.play(FadeIn(clean_data), Write(clean_label))
        
        arrow = Arrow(boxes[-1].get_right() + RIGHT * 0.1, clean_data.get_left() - LEFT * 0.1, color=WHITE)
        self.play(Create(arrow))
        
        self.wait(0.5)
        self.play(FadeOut(raw_data), FadeOut(raw_label), FadeOut(boxes), FadeOut(labels),
                  FadeOut(clean_data), FadeOut(clean_label), FadeOut(arrow), FadeOut(title))

    def show_sequencing_structure(self):
        title = Text("Sequencing & Structure", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        # Temporal Sequences - Using BLUE instead of CYAN
        seq_box = Rectangle(width=4, height=2.5, fill_opacity=0.7, fill_color=BLUE_C, stroke_color=WHITE)
        seq_box.move_to(LEFT * 3.5 + UP * 0.5)
        seq_label = Text("Temporal Sequences\n10 timesteps x 52 features", font_size=22, color=WHITE)
        seq_label.move_to(seq_box.get_center())
        
        grid = VGroup()
        for i in range(8):
            for j in range(5):
                rect = Rectangle(width=0.15, height=0.15, fill_opacity=0.6, fill_color=BLUE, stroke_color=WHITE)
                rect.move_to(LEFT * 3.5 + j * 0.25 + i * 0.3 * DOWN)
                grid.add(rect)
        
        self.play(FadeIn(seq_box), Write(seq_label), FadeIn(grid))
        
        # Structural Data
        struct_box = Rectangle(width=4, height=2.5, fill_opacity=0.7, fill_color=GREEN, stroke_color=WHITE)
        struct_box.move_to(RIGHT * 3.5 + UP * 0.5)
        struct_label = Text("Structural Data\n200 Nodes, 52 Features", font_size=22, color=WHITE)
        struct_label.move_to(struct_box.get_center())
        
        nodes = VGroup()
        for i in range(15):
            x = 3.5 + np.random.uniform(-1.8, 1.8)
            y = 0.5 + np.random.uniform(-1.8, 1.8)
            node = Dot(point=np.array([x, y, 0]), radius=0.08, color=GREEN_B)
            nodes.add(node)
        
        edges = VGroup()
        for i in range(20):
            idx1 = np.random.randint(0, len(nodes))
            idx2 = np.random.randint(0, len(nodes))
            if idx1 != idx2:
                edge = Line(nodes[idx1].get_center(), nodes[idx2].get_center(), color=GREEN_E, stroke_width=1)
                edges.add(edge)
        
        self.play(FadeIn(struct_box), Write(struct_label))
        self.play(FadeIn(nodes), Create(edges))
        
        arrow = Arrow(seq_box.get_right() + RIGHT * 0.1, struct_box.get_left() - LEFT * 0.1, color=YELLOW)
        arrow_text = Text("Both\nBranches", font_size=16, color=YELLOW)
        arrow_text.next_to(arrow, UP, buff=0.1)
        self.play(Create(arrow), Write(arrow_text))
        
        self.wait(0.5)
        self.play(FadeOut(seq_box), FadeOut(seq_label), FadeOut(grid),
                  FadeOut(struct_box), FadeOut(struct_label), FadeOut(nodes), FadeOut(edges),
                  FadeOut(arrow), FadeOut(arrow_text), FadeOut(title))

    def show_parallel_extraction(self):
        title = Text("Parallel Feature Extraction", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        # LSTM Branch
        lstm_box = Rectangle(width=4, height=3.5, fill_opacity=0.7, fill_color=BLUE, stroke_color=WHITE)
        lstm_box.move_to(LEFT * 4)
        lstm_label = Text("LSTM Network\nTemporal Patterns\nHidden Layers: 3 x 50\nOutput: 50-dim", font_size=20, color=WHITE)
        lstm_label.move_to(lstm_box.get_center())
        
        lstm_cells = VGroup()
        for i in range(5):
            rect = Rectangle(width=0.5, height=0.5, fill_opacity=0.8, fill_color=BLUE_B, stroke_color=WHITE)
            rect.move_to(LEFT * 4 + (i - 2) * 0.7 + DOWN * 0.2)
            lstm_cells.add(rect)
        
        self.play(FadeIn(lstm_box), Write(lstm_label), FadeIn(lstm_cells))
        
        # GNN Branch
        gnn_box = Rectangle(width=4, height=3.5, fill_opacity=0.7, fill_color=GREEN, stroke_color=WHITE)
        gnn_box.move_to(RIGHT * 4)
        gnn_label = Text("GNN Network\nStructural Patterns\nGraph 1: 32 units\nGraph 2: 16 units", font_size=20, color=WHITE)
        gnn_label.move_to(gnn_box.get_center())
        
        gnn_nodes = VGroup()
        for i in range(12):
            x = 4 + np.random.uniform(-1.8, 1.8)
            y = 0.5 + np.random.uniform(-1.8, 1.8)
            node = Dot(point=np.array([x, y, 0]), radius=0.08, color=GREEN_B)
            gnn_nodes.add(node)
        
        gnn_edges = VGroup()
        for i in range(15):
            idx1 = np.random.randint(0, len(gnn_nodes))
            idx2 = np.random.randint(0, len(gnn_nodes))
            if idx1 != idx2:
                edge = Line(gnn_nodes[idx1].get_center(), gnn_nodes[idx2].get_center(), color=GREEN_E, stroke_width=1)
                gnn_edges.add(edge)
        
        self.play(FadeIn(gnn_box), Write(gnn_label))
        self.play(FadeIn(gnn_nodes), Create(gnn_edges))
        
        arrow = Arrow(LEFT * 2, RIGHT * 2, color=YELLOW)
        arrow.move_to(UP * 1.5)
        self.play(Create(arrow))
        
        lstm_out = Rectangle(width=2, height=0.8, fill_opacity=0.8, fill_color=BLUE_C)
        lstm_out.move_to(LEFT * 4 + DOWN * 2.5)
        lstm_out_label = Text("50-dim", font_size=16, color=WHITE)
        lstm_out_label.move_to(lstm_out.get_center())
        self.play(FadeIn(lstm_out), Write(lstm_out_label))
        
        gnn_out = Rectangle(width=2, height=0.8, fill_opacity=0.8, fill_color=GREEN_C)
        gnn_out.move_to(RIGHT * 4 + DOWN * 2.5)
        gnn_out_label = Text("50-dim", font_size=16, color=WHITE)
        gnn_out_label.move_to(gnn_out.get_center())
        self.play(FadeIn(gnn_out), Write(gnn_out_label))
        
        self.wait(0.5)
        self.play(FadeOut(lstm_box), FadeOut(lstm_label), FadeOut(lstm_cells),
                  FadeOut(gnn_box), FadeOut(gnn_label), FadeOut(gnn_nodes), FadeOut(gnn_edges),
                  FadeOut(arrow), FadeOut(lstm_out), FadeOut(lstm_out_label),
                  FadeOut(gnn_out), FadeOut(gnn_out_label), FadeOut(title))

    def show_fusion_processing(self):
        title = Text("Fusion Processing", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        vector1 = Rectangle(width=2.5, height=1.2, fill_opacity=0.8, fill_color=BLUE_C)
        vector1.move_to(LEFT * 4 + UP * 1)
        vec1_label = Text("LSTM\n50-dim", font_size=18, color=WHITE)
        vec1_label.move_to(vector1.get_center())
        
        vector2 = Rectangle(width=2.5, height=1.2, fill_opacity=0.8, fill_color=GREEN_C)
        vector2.move_to(LEFT * 4 + DOWN * 1)
        vec2_label = Text("GNN\n50-dim", font_size=18, color=WHITE)
        vec2_label.move_to(vector2.get_center())
        
        self.play(FadeIn(vector1), Write(vec1_label), FadeIn(vector2), Write(vec2_label))
        
        concat_box = Rectangle(width=4, height=2.5, fill_opacity=0.7, fill_color=ORANGE, stroke_color=WHITE)
        concat_box.move_to(ORIGIN)
        concat_label = Text("Concatenation\n100-dim", font_size=22, color=WHITE)
        concat_label.move_to(concat_box.get_center())
        
        arrow1 = Arrow(vector1.get_right() + RIGHT * 0.1, concat_box.get_left() - LEFT * 0.1, color=WHITE)
        arrow2 = Arrow(vector2.get_right() + RIGHT * 0.1, concat_box.get_left() - LEFT * 0.1, color=WHITE)
        
        self.play(Create(arrow1), Create(arrow2), FadeIn(concat_box), Write(concat_label))
        
        dense_box = Rectangle(width=3.5, height=2, fill_opacity=0.8, fill_color=PURPLE, stroke_color=WHITE)
        dense_box.next_to(concat_box, RIGHT, buff=1.5)
        dense_label = Text("Dense Layer\nBatchNorm + ReLU\n32-dim", font_size=20, color=WHITE)
        dense_label.move_to(dense_box.get_center())
        
        arrow3 = Arrow(concat_box.get_right() + RIGHT * 0.1, dense_box.get_left() - LEFT * 0.1, color=YELLOW)
        self.play(Create(arrow3), FadeIn(dense_box), Write(dense_label))
        
        state_box = Rectangle(width=2.5, height=1.5, fill_opacity=0.8, fill_color=GREEN, stroke_color=WHITE)
        state_box.next_to(dense_box, RIGHT, buff=1.5)
        state_label = Text("State\n32-dim", font_size=20, color=WHITE)
        state_label.move_to(state_box.get_center())
        
        arrow4 = Arrow(dense_box.get_right() + RIGHT * 0.1, state_box.get_left() - LEFT * 0.1, color=YELLOW)
        self.play(Create(arrow4), FadeIn(state_box), Write(state_label))
        
        self.wait(0.5)
        self.play(FadeOut(vector1), FadeOut(vec1_label), FadeOut(vector2), FadeOut(vec2_label),
                  FadeOut(arrow1), FadeOut(arrow2), FadeOut(concat_box), FadeOut(concat_label),
                  FadeOut(arrow3), FadeOut(dense_box), FadeOut(dense_label),
                  FadeOut(arrow4), FadeOut(state_box), FadeOut(state_label), FadeOut(title))

    def show_qlearning_agent(self):
        title = Text("Q-Learning Agent", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        state_box = Rectangle(width=2.5, height=1.5, fill_opacity=0.8, fill_color=BLUE_C)
        state_box.move_to(LEFT * 5)
        state_label = Text("State\n32-dim", font_size=20, color=WHITE)
        state_label.move_to(state_box.get_center())
        self.play(FadeIn(state_box), Write(state_label))
        
        q_network = Rectangle(width=4, height=3.5, fill_opacity=0.7, fill_color=PURPLE, stroke_color=WHITE)
        q_network.move_to(ORIGIN)
        q_label = Text("Deep Q-Network (DQN)\nDense: 64 units\nBatchNorm + ReLU\nOutput: 3 Q-Values", font_size=20, color=WHITE)
        q_label.move_to(q_network.get_center())
        
        arrow1 = Arrow(state_box.get_right() + RIGHT * 0.1, q_network.get_left() - LEFT * 0.1, color=YELLOW)
        self.play(Create(arrow1), FadeIn(q_network), Write(q_label))
        
        q_values = VGroup()
        values = ["Action 0\nNormal", "Action 1\nKnown Attack", "Action 2\nZero-Day"]
        colors_list = [GREEN, YELLOW, RED]
        
        for i, (val, color) in enumerate(zip(values, colors_list)):
            box = Rectangle(width=2, height=2, fill_opacity=0.8, fill_color=color, stroke_color=WHITE)
            box.move_to(RIGHT * 3 + i * 2.5)
            text = Text(val, font_size=16, color=WHITE)
            text.move_to(box.get_center())
            q_values.add(box, text)
            
            arrow = Arrow(q_network.get_right() + RIGHT * 0.1, box.get_left() - LEFT * 0.1, color=WHITE)
            self.play(Create(arrow), FadeIn(box), Write(text), run_time=0.5)
        
        epsilon_label = Text("ε-Greedy Policy\nε=1.0 → 0.01", font_size=20, color=YELLOW)
        epsilon_label.move_to(UP * 2.5)
        self.play(Write(epsilon_label))
        
        self.wait(0.5)
        self.play(FadeOut(state_box), FadeOut(state_label), FadeOut(arrow1),
                  FadeOut(q_network), FadeOut(q_label), FadeOut(q_values),
                  FadeOut(epsilon_label), FadeOut(title))

    def show_reward_system(self):
        title = Text("Action & Reward System", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        actions = ["Normal Traffic", "Known Attack", "Zero-Day"]
        colors_list = [GREEN, YELLOW, RED]
        rewards = ["+1", "+1.5", "+3"]
        
        action_boxes = VGroup()
        for i, (action, color, reward) in enumerate(zip(actions, colors_list, rewards)):
            box = Rectangle(width=3.5, height=2.5, fill_opacity=0.7, fill_color=color, stroke_color=WHITE)
            box.move_to(LEFT * 3.5 + i * 3.5 + UP * 0.5)
            
            action_text = Text(action, font_size=20, color=WHITE)
            action_text.move_to(box.get_center())
            
            reward_text = Text(f"Reward: {reward}", font_size=24, color=YELLOW, weight=BOLD)
            reward_text.next_to(box, DOWN, buff=0.3)
            
            action_boxes.add(box, action_text, reward_text)
            
            self.play(FadeIn(box), Write(action_text), Write(reward_text), run_time=0.5)
        
        env_text = Text("Environment\nFeedback", font_size=24, color=WHITE)
        env_text.move_to(UP * 2.5)
        self.play(Write(env_text))
        
        arrows = VGroup()
        for i in range(3):
            arrow = Arrow(LEFT * 3.5 + i * 3.5 + DOWN * 0.5, LEFT * 3.5 + i * 3.5 + DOWN * 1.5, color=YELLOW)
            arrows.add(arrow)
        self.play(Create(arrows))
        
        highlight = SurroundingRectangle(action_boxes[4], color=RED, stroke_width=4)
        self.play(Create(highlight), run_time=0.5)
        self.play(FadeOut(highlight), run_time=0.5)
        
        self.wait(0.5)
        self.play(FadeOut(action_boxes), FadeOut(arrows), FadeOut(env_text), FadeOut(title))

    def show_training_mechanisms(self):
        title = Text("Training Mechanisms", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        buffer_box = Rectangle(width=5, height=2.5, fill_opacity=0.7, fill_color=BLUE, stroke_color=WHITE)
        buffer_box.move_to(LEFT * 4)
        buffer_label = Text("Experience Buffer\n10,000 samples\n(s, a, r, s')", font_size=20, color=WHITE)
        buffer_label.move_to(buffer_box.get_center())
        
        self.play(FadeIn(buffer_box), Write(buffer_label))
        
        replay_box = Rectangle(width=5, height=2.5, fill_opacity=0.7, fill_color=GREEN, stroke_color=WHITE)
        replay_box.move_to(RIGHT * 4)
        replay_label = Text("Experience Replay\nRandom Batch Sampling\nBreak Correlations", font_size=20, color=WHITE)
        replay_label.move_to(replay_box.get_center())
        
        arrow = Arrow(buffer_box.get_right() + RIGHT * 0.1, replay_box.get_left() - LEFT * 0.1, color=YELLOW)
        self.play(Create(arrow), FadeIn(replay_box), Write(replay_label))
        
        target_box = Rectangle(width=4, height=2, fill_opacity=0.7, fill_color=PURPLE, stroke_color=WHITE)
        target_box.move_to(LEFT * 4 + DOWN * 3)
        target_label = Text("Target Q-Network\nUpdated every 100 steps", font_size=18, color=WHITE)
        target_label.move_to(target_box.get_center())
        
        arrow2 = Arrow(replay_box.get_center() + DOWN * 1, target_box.get_center() + UP * 1, color=YELLOW)
        self.play(Create(arrow2), FadeIn(target_box), Write(target_label))
        
        self.wait(0.5)
        self.play(FadeOut(buffer_box), FadeOut(buffer_label), FadeOut(replay_box), FadeOut(replay_label),
                  FadeOut(target_box), FadeOut(target_label), FadeOut(arrow), FadeOut(arrow2), FadeOut(title))

    def show_results(self):
        title = Text("Model Update & Results", font_size=36, color=BLUE)
        title.to_edge(UP)
        self.play(Write(title))
        
        metrics = [
            ("Overall Accuracy", "99.81%", GREEN),
            ("Zero-Day Detection", "99.63%", GREEN),
            ("F1-Score", "0.9970", GREEN),
            ("False Positive Rate", "0.046%", GREEN),
            ("AUC-ROC", "0.996", GREEN),
        ]
        
        metric_boxes = VGroup()
        for i, (metric, value, color) in enumerate(zip(metrics)):
            box = Rectangle(width=3.5, height=1.2, fill_opacity=0.7, fill_color=color, stroke_color=WHITE)
            box.move_to(LEFT * 4 + i * 2.8 + UP * 1.5)
            
            metric_text = Text(f"{metric}: {value}", font_size=18, color=WHITE)
            metric_text.move_to(box.get_center())
            
            metric_boxes.add(box, metric_text)
            self.play(FadeIn(box), Write(metric_text), run_time=0.4)
        
        chart_title = Text("Performance Comparison", font_size=24, color=WHITE)
        chart_title.move_to(UP * 2.5)
        self.play(Write(chart_title))
        
        models = ["GNN", "LSTM", "HPDML"]
        accuracies = [0.85, 0.985, 0.9981]
        colors_list = [RED, YELLOW, GREEN]
        
        bar_group = VGroup()
        for i, (model, acc, color) in enumerate(zip(models, accuracies, colors_list)):
            bar = Rectangle(width=0.8, height=acc * 3, fill_opacity=0.8, fill_color=color, stroke_color=WHITE)
            bar.move_to(LEFT * 3 + i * 2 + DOWN * 0.5)
            bar_label = Text(f"{model}\n{acc*100:.1f}%", font_size=16, color=WHITE)
            bar_label.next_to(bar, UP, buff=0.1)
            bar_group.add(bar, bar_label)
            
            self.play(FadeIn(bar), Write(bar_label), run_time=0.5)
        
        success = Text("✅ Model Training Complete!", font_size=36, color=GREEN, weight=BOLD)
        success.move_to(DOWN * 3.5)
        self.play(Write(success))
        
        glow = VGroup()
        for _ in range(3):
            circle = Circle(radius=0.5, color=GREEN, fill_opacity=0.2)
            circle.move_to(DOWN * 3.5)
            glow.add(circle)
        
        self.play(*[circle.animate.scale(5).set_opacity(0) for circle in glow], run_time=2)
        
        self.wait(0.5)
        self.play(FadeOut(metric_boxes), FadeOut(chart_title), FadeOut(bar_group), FadeOut(success), FadeOut(title))

    def show_final_summary(self):
        self.begin_ambient_camera_rotation(rate=0.2)
        
        main_title = Text("HPDML Model", font_size=60, color=BLUE, weight=BOLD)
        main_title.move_to(UP * 2.5)
        self.play(Write(main_title))
        
        stats = VGroup(
            Text("Overall Accuracy: 99.81%", font_size=32, color=GREEN),
            Text("Zero-Day Detection: 99.63%", font_size=32, color=GREEN),
            Text("F1-Score: 0.9970", font_size=32, color=GREEN),
            Text("FPR: 0.046% | AUC: 0.996", font_size=32, color=YELLOW),
        )
        stats.arrange(DOWN, buff=0.4)
        stats.move_to(ORIGIN)
        self.play(Write(stats))
        
        subtitle = Text("Integrating Temporal, Structural & Adaptive Learning", font_size=28, color=WHITE)
        subtitle.move_to(DOWN * 3)
        self.play(Write(subtitle))
        
        glow = VGroup()
        for _ in range(5):
            circle = Circle(radius=1, color=BLUE, fill_opacity=0.15)
            circle.move_to(ORIGIN)
            glow.add(circle)
        
        self.play(
            *[circle.animate.scale(8).set_opacity(0) for circle in glow],
            run_time=3
        )
        
        self.wait(1)
        self.stop_ambient_camera_rotation()
        
        thank_you = Text("Thank You!", font_size=48, color=YELLOW, weight=BOLD)
        thank_you.move_to(DOWN * 3.5)
        self.play(Write(thank_you))
        
        self.wait(2)
        self.play(FadeOut(main_title), FadeOut(stats), FadeOut(subtitle), FadeOut(thank_you))


# To render the animation, use:
# manim -pqh hpdml_complete_3d_fixed.py HPDMLComplete3D
# manim -pqh --format=gif hpdml_complete_3d_fixed.py HPDMLComplete3D