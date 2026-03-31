import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import torch
import torch.nn as nn
from torchvision import models, transforms


MODEL_PATH = "best_cifar10_resnet18.pth"


class CIFAR10App:
    def __init__(self, root):
        self.root = root
        self.root.title("CIFAR-10 Local Classifier")
        self.root.geometry("700x650")
        self.root.resizable(False, False)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.class_names = self.load_model()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        self.current_image = None
        self.tk_image = None

        self.title_label = tk.Label(
            root,
            text="CIFAR-10 Image Classifier",
            font=("Arial", 18, "bold")
        )
        self.title_label.pack(pady=10)

        self.info_label = tk.Label(
            root,
            text="Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck",
            wraplength=650,
            justify="center",
            font=("Arial", 10)
        )
        self.info_label.pack(pady=5)

        self.select_button = tk.Button(
            root,
            text="Choose Image",
            command=self.choose_image,
            font=("Arial", 12),
            width=20
        )
        self.select_button.pack(pady=10)

        self.image_label = tk.Label(root)
        self.image_label.pack(pady=10)

        self.predict_button = tk.Button(
            root,
            text="Predict",
            command=self.predict,
            font=("Arial", 12),
            width=20,
            state="disabled"
        )
        self.predict_button.pack(pady=10)

        self.result_label = tk.Label(
            root,
            text="Prediction: ",
            font=("Arial", 14, "bold")
        )
        self.result_label.pack(pady=10)

        self.confidence_label = tk.Label(
            root,
            text="Confidence: ",
            font=("Arial", 12)
        )
        self.confidence_label.pack(pady=5)

        self.top3_label = tk.Label(
            root,
            text="Top 3 predictions:",
            font=("Arial", 12),
            justify="left"
        )
        self.top3_label.pack(pady=10)

    def load_model(self):
        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)

            class_names = checkpoint["class_names"]
            num_classes = checkpoint["num_classes"]

            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self.device)
            model.eval()

            return model, class_names
        except FileNotFoundError:
            messagebox.showerror(
                "Model Not Found",
                f"Could not find {MODEL_PATH}.\nMake sure you trained the model first."
            )
            self.root.destroy()
            raise
        except Exception as e:
            messagebox.showerror("Error Loading Model", str(e))
            self.root.destroy()
            raise

    def choose_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.gif"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        try:
            image = Image.open(file_path).convert("RGB")
            self.current_image = image

            preview = image.copy()
            preview.thumbnail((350, 350))
            self.tk_image = ImageTk.PhotoImage(preview)

            self.image_label.config(image=self.tk_image)
            self.result_label.config(text="Prediction: ")
            self.confidence_label.config(text="Confidence: ")
            self.top3_label.config(text="Top 3 predictions:")
            self.predict_button.config(state="normal")

        except Exception as e:
            messagebox.showerror("Image Error", f"Could not open image.\n{e}")

    def predict(self):
        if self.current_image is None:
            messagebox.showwarning("No Image", "Please choose an image first.")
            return

        try:
            image_tensor = self.transform(self.current_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)

                confidence, predicted_idx = torch.max(probabilities, dim=1)
                predicted_class = self.class_names[predicted_idx.item()]
                confidence_score = confidence.item()

                top3_probs, top3_indices = torch.topk(probabilities, 3)
                top3_text = "Top 3 predictions:\n"
                for prob, idx in zip(top3_probs[0], top3_indices[0]):
                    class_name = self.class_names[idx.item()]
                    top3_text += f"{class_name}: {prob.item():.4f}\n"

            self.result_label.config(text=f"Prediction: {predicted_class}")
            self.confidence_label.config(text=f"Confidence: {confidence_score:.4f}")
            self.top3_label.config(text=top3_text)

        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))


def main():
    root = tk.Tk()
    app = CIFAR10App(root)
    root.mainloop()


if __name__ == "__main__":
    main()