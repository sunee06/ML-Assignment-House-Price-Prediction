import os
import tkinter as tk
from tkinter import ttk, messagebox

import pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from train_model import DATA_PATH, MODEL_PATH, train_house_price_model
from utils.model_utils import load_dataset, load_model, validate_house_inputs

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class HousePriceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("House Price Prediction - ML GUI Project")
        self.root.geometry("1050x680")
        self.root.minsize(940, 620)
        self.model = None
        self.data = load_dataset(DATA_PATH)

        self.locations = sorted(self.data["location"].unique().tolist())
        self.create_widgets()

    def create_widgets(self):
        title = tk.Label(
            self.root,
            text="Real World ML Project: House Price Prediction",
            font=("Arial", 20, "bold"),
            pady=10,
        )
        title.pack(fill="x")

        main_frame = tk.Frame(self.root, padx=15, pady=10)
        main_frame.pack(fill="both", expand=True)

        left_frame = tk.LabelFrame(main_frame, text="House Details", padx=15, pady=12)
        left_frame.pack(side="left", fill="y", padx=(0, 12))

        right_frame = tk.Frame(main_frame)
        right_frame.pack(side="right", fill="both", expand=True)

        self.entries = {}
        fields = [
            ("Area (sq ft)", "area", "1200"),
            ("Bedrooms", "bedrooms", "3"),
            ("Bathrooms", "bathrooms", "2"),
            ("House Age (years)", "age", "5"),
            ("Distance to City (km)", "distance", "8"),
        ]

        for row, (label, key, default) in enumerate(fields):
            tk.Label(left_frame, text=label, font=("Arial", 11)).grid(
                row=row, column=0, sticky="w", pady=6
            )
            entry = tk.Entry(left_frame, width=24, font=("Arial", 11))
            entry.insert(0, default)
            entry.grid(row=row, column=1, pady=6, padx=8)
            self.entries[key] = entry

        tk.Label(left_frame, text="Location", font=("Arial", 11)).grid(
            row=5, column=0, sticky="w", pady=6
        )
        self.location_var = tk.StringVar(value=self.locations[0])
        location_menu = ttk.Combobox(
            left_frame,
            textvariable=self.location_var,
            values=self.locations,
            state="readonly",
            width=22,
            font=("Arial", 10),
        )
        location_menu.grid(row=5, column=1, pady=6, padx=8)

        tk.Button(
            left_frame,
            text="Train Model",
            command=self.train_model,
            width=25,
            bg="#2d7d46",
            fg="white",
            font=("Arial", 11, "bold"),
        ).grid(row=6, column=0, columnspan=2, pady=(18, 6))

        tk.Button(
            left_frame,
            text="Predict Price",
            command=self.predict_price,
            width=25,
            bg="#1f5f99",
            fg="white",
            font=("Arial", 11, "bold"),
        ).grid(row=7, column=0, columnspan=2, pady=6)

        tk.Button(
            left_frame,
            text="Show Dataset Summary",
            command=self.show_dataset_summary,
            width=25,
            font=("Arial", 11),
        ).grid(row=8, column=0, columnspan=2, pady=6)

        tk.Button(
            left_frame,
            text="Clear Fields",
            command=self.clear_fields,
            width=25,
            font=("Arial", 11),
        ).grid(row=9, column=0, columnspan=2, pady=6)

        self.result_label = tk.Label(
            left_frame,
            text="Prediction will appear here.",
            wraplength=300,
            justify="left",
            font=("Arial", 12, "bold"),
            fg="#222222",
            pady=15,
        )
        self.result_label.grid(row=10, column=0, columnspan=2, sticky="w")

        self.status_text = tk.Text(right_frame, height=10, font=("Consolas", 10), wrap="word")
        self.status_text.pack(fill="x")
        self.status_text.insert(
            "end",
            "Welcome! Click 'Train Model' to train the ML model, then enter house details and click 'Predict Price'.\n",
        )
        self.status_text.config(state="disabled")

        chart_frame = tk.LabelFrame(right_frame, text="Output Visualization", padx=8, pady=8)
        chart_frame.pack(fill="both", expand=True, pady=(10, 0))
        self.chart_frame = chart_frame
        self.plot_dataset_chart()

    def write_status(self, message):
        self.status_text.config(state="normal")
        self.status_text.insert("end", message + "\n")
        self.status_text.see("end")
        self.status_text.config(state="disabled")

    def train_model(self):
        try:
            results = train_house_price_model()
            self.model = load_model(MODEL_PATH)
            message = (
                "Model trained successfully!\n"
                f"Training records: {results['training_records']}\n"
                f"Testing records: {results['testing_records']}\n"
                f"MAE: {results['mae']} lacs\n"
                f"RMSE: {results['rmse']} lacs\n"
                f"R2 Score: {results['r2_score']}"
            )
            self.write_status(message)
            self.result_label.config(text="Model is ready. Enter details and predict price.")
            self.plot_actual_vs_predicted()
            messagebox.showinfo("Training Complete", message)
        except Exception as exc:
            messagebox.showerror("Training Error", str(exc))

    def predict_price(self):
        try:
            if self.model is None:
                self.model = load_model(MODEL_PATH)

            area, bedrooms, bathrooms, age, distance, location = validate_house_inputs(
                self.entries["area"].get(),
                self.entries["bedrooms"].get(),
                self.entries["bathrooms"].get(),
                self.entries["age"].get(),
                self.entries["distance"].get(),
                self.location_var.get(),
            )

            input_data = pd.DataFrame(
                [
                    {
                        "area_sqft": area,
                        "bedrooms": bedrooms,
                        "bathrooms": bathrooms,
                        "house_age_years": age,
                        "distance_to_city_km": distance,
                        "location": location,
                    }
                ]
            )
            prediction = float(self.model.predict(input_data)[0])
            result = f"Estimated House Price: PKR {prediction:.2f} lacs"
            self.result_label.config(text=result)
            self.write_status(result)
            self.plot_prediction_point(area, prediction)
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))

    def clear_fields(self):
        defaults = {
            "area": "",
            "bedrooms": "",
            "bathrooms": "",
            "age": "",
            "distance": "",
        }
        for key, value in defaults.items():
            self.entries[key].delete(0, "end")
            self.entries[key].insert(0, value)
        self.result_label.config(text="Fields cleared. Enter new house details.")

    def show_dataset_summary(self):
        summary = (
            f"Dataset records: {len(self.data)}\n"
            f"Locations: {', '.join(self.locations)}\n"
            f"Average price: {self.data['price_lacs'].mean():.2f} lacs\n"
            f"Minimum price: {self.data['price_lacs'].min():.2f} lacs\n"
            f"Maximum price: {self.data['price_lacs'].max():.2f} lacs"
        )
        self.write_status(summary)
        messagebox.showinfo("Dataset Summary", summary)

    def clear_chart(self):
        for widget in self.chart_frame.winfo_children():
            widget.destroy()

    def plot_dataset_chart(self):
        self.clear_chart()
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
        ax.scatter(self.data["area_sqft"], self.data["price_lacs"], alpha=0.70)
        ax.set_title("House Area vs Price")
        ax.set_xlabel("Area (sq ft)")
        ax.set_ylabel("Price (PKR lacs)")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_actual_vs_predicted(self):
        # This chart is recreated using the saved training image only if needed.
        self.clear_chart()
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
        sample = self.data.sample(40, random_state=8)
        X_sample = sample.drop(columns=["price_lacs"])
        actual = sample["price_lacs"]
        predicted = self.model.predict(X_sample)
        ax.scatter(actual, predicted, alpha=0.75)
        ax.set_title("Actual vs Predicted Prices")
        ax.set_xlabel("Actual Price (PKR lacs)")
        ax.set_ylabel("Predicted Price (PKR lacs)")
        min_val = min(actual.min(), predicted.min())
        max_val = max(actual.max(), predicted.max())
        ax.plot([min_val, max_val], [min_val, max_val], linestyle="--")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def plot_prediction_point(self, area, prediction):
        self.clear_chart()
        fig = Figure(figsize=(6.5, 4.2), dpi=100)
        ax = fig.add_subplot(111)
        ax.scatter(self.data["area_sqft"], self.data["price_lacs"], alpha=0.50, label="Dataset houses")
        ax.scatter([area], [prediction], s=120, marker="x", label="Your prediction")
        ax.set_title("Predicted House Price Compared with Dataset")
        ax.set_xlabel("Area (sq ft)")
        ax.set_ylabel("Price (PKR lacs)")
        ax.legend()
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    window = tk.Tk()
    app = HousePriceApp(window)
    window.mainloop()
