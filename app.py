import sys
import numpy as np
import pandas as pd

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QComboBox, QFileDialog, QGroupBox,
    QSpinBox, QDoubleSpinBox, QCheckBox, QFormLayout, QMessageBox, QSplitter
)
import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from scipy.spatial import ConvexHull
from scipy.interpolate import splprep, splev
from scipy.stats import gaussian_kde

from sklearn.datasets import make_blobs, make_moons, make_circles, load_digits
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, silhouette_score

from shapely.geometry import Polygon, MultiPoint
from shapely.validation import make_valid

# ---------------------------------------------------------------------------
# Math & Geometry Helpers
# ---------------------------------------------------------------------------

def calculate_blob_area(x, y):
    return 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))

def calculate_blob_perimeter(x, y):
    x_c = np.append(x, x[0])
    y_c = np.append(y, y[0])
    return np.sum(np.sqrt(np.diff(x_c)**2 + np.diff(y_c)**2))

def compute_blob_around_points(points, method="convex_hull", level=0.2,
                               degree=3, smoothing=0.0, offset=0.0, n_samples=200):
    if len(points) < 4: return None
    points = np.asarray(points)
    boundary_pts = None

    if method == "convex_hull":
        try:
            hull = ConvexHull(points)
            boundary_pts = points[hull.vertices]
        except Exception: return None
        centroid = boundary_pts.mean(axis=0)
        if offset != 0:
            boundary_pts = boundary_pts + (boundary_pts - centroid) * offset

    elif method == "density_kde":
        kde = gaussian_kde(points.T, bw_method=0.25)
        x_min, x_max = points[:, 0].min() - 1, points[:, 0].max() + 1
        y_min, y_max = points[:, 1].min() - 1, points[:, 1].max() + 1
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100), np.linspace(y_min, y_max, 100))
        Z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        threshold = np.percentile(Z, level * 100)
        
        fig_t, ax_t = plt.subplots()
        cs = ax_t.contour(xx, yy, Z, levels=[threshold])
        plt.close(fig_t)
        
        if not cs.allsegs or not cs.allsegs[0]: return None
        seg = max(cs.allsegs[0], key=len)
        if len(seg) < 4: return None
        boundary_pts = seg

    closed = np.vstack([boundary_pts, boundary_pts[0]])
    try:
        tck, _ = splprep([closed[:, 0], closed[:, 1]], s=smoothing,
                         k=min(degree, len(closed) - 1), per=True)
    except Exception: return None

    u_new = np.linspace(0, 1, n_samples)
    x_new, y_new = splev(u_new, tck)
    return np.asarray(x_new), np.asarray(y_new), boundary_pts

def compute_decision_boundary_blobs(X, y, classifier, degree=3, smoothing=0.0, n_samples=300):
    if classifier is None: return []
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    res = 150
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, res), np.linspace(y_min, y_max, res))
    grid = np.c_[xx.ravel(), yy.ravel()]

    if hasattr(classifier, "decision_function") and len(np.unique(y)) == 2:
        try:
            Zd = classifier.decision_function(grid).reshape(xx.shape)
            fig_t, ax_t = plt.subplots()
            cs = ax_t.contour(xx, yy, Zd, levels=[0])
            segs = cs.allsegs[0] if cs.allsegs and cs.allsegs[0] else []
            plt.close(fig_t)

            blobs = []
            for seg in segs:
                if len(seg) < 4: continue
                closed = np.vstack([seg, seg[0]])
                try:
                    tck, _ = splprep([closed[:, 0], closed[:, 1]], s=smoothing,
                                     k=min(degree, len(closed) - 1), per=True)
                    u_new = np.linspace(0, 1, n_samples)
                    x_new, y_new = splev(u_new, tck)
                    blobs.append((np.asarray(x_new), np.asarray(y_new)))
                except Exception: continue
            if blobs: return blobs
        except Exception: pass

    Z = classifier.predict(grid).reshape(xx.shape)
    dy = np.zeros_like(Z, dtype=bool)
    dx = np.zeros_like(Z, dtype=bool)
    dy[1:] = Z[1:] != Z[:-1]
    dx[:, 1:] = Z[:, 1:] != Z[:, :-1]
    mask = dy | dx
    bpts = np.column_stack([xx[mask], yy[mask]])

    if len(bpts) < 6: return []
    db = DBSCAN(eps=(x_max - x_min) / 30, min_samples=4).fit(bpts)
    blobs = []
    for label in set(db.labels_):
        if label == -1: continue
        cluster_pts = bpts[db.labels_ == label]
        if len(cluster_pts) < 6: continue
        c = cluster_pts.mean(axis=0)
        angles = np.arctan2(cluster_pts[:, 1] - c[1], cluster_pts[:, 0] - c[0])
        ordered = cluster_pts[np.argsort(angles)]
        closed = np.vstack([ordered, ordered[0]])
        try:
            tck, _ = splprep([closed[:, 0], closed[:, 1]], s=smoothing,
                             k=min(degree, len(closed) - 1), per=True)
            u_new = np.linspace(0, 1, n_samples)
            x_new, y_new = splev(u_new, tck)
            blobs.append((np.asarray(x_new), np.asarray(y_new)))
        except Exception: continue
    return blobs


# ---------------------------------------------------------------------------
# Main application window
# ---------------------------------------------------------------------------

class BSplineBlobApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("B-Spline Blob Visualizer, Analytics & Geometry")
        self.resize(1400, 900)

        self.X, self.y = None, None
        self.classifier = None
        self.current_blobs = []
        self.scatter_artist = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)

        # ---------------- Left control panel ---------------------------
        left = QWidget()
        left.setFixedWidth(380)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(4, 4, 4, 4)

        # Dataset Group
        ds_group = QGroupBox("Dataset")
        ds_layout = QVBoxLayout(ds_group)
        self.ds_combo = QComboBox()
        self.ds_combo.addItems(["Blobs (3 clusters)", "Moons (2 classes)", "Circles (2 classes)",
                                "Blobs (5 clusters)", "XOR problem", "Digits (PCA 2D)"])
        self.ds_combo.currentIndexChanged.connect(self.generate_dataset)
        ds_layout.addWidget(self.ds_combo)
        self.load_btn = QPushButton("Load Custom CSV…")
        self.load_btn.clicked.connect(self.load_csv)
        ds_layout.addWidget(self.load_btn)
        left_layout.addWidget(ds_group)

        # Classifier Group
        clf_group = QGroupBox("Classifier / Labels")
        clf_layout = QFormLayout(clf_group)
        self.clf_combo = QComboBox()
        self.clf_combo.addItems(["Original labels", "KMeans clustering", "Logistic Regression", 
                                 "SVM (RBF)", "Random Forest"])
        self.clf_combo.currentIndexChanged.connect(self.train_classifier)
        clf_layout.addRow("Method:", self.clf_combo)
        self.n_clust_spin = QSpinBox()
        self.n_clust_spin.setRange(2, 10)
        self.n_clust_spin.setValue(3)
        clf_layout.addRow("N clusters (KMeans):", self.n_clust_spin)
        left_layout.addWidget(clf_group)

        # Spline Params Group
        blob_group = QGroupBox("B-Spline Blob Parameters (Live)")
        blob_layout = QFormLayout(blob_group)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Around clusters", "At decision boundary"])
        self.mode_combo.currentIndexChanged.connect(self.redraw)
        blob_layout.addRow("Mode:", self.mode_combo)

        self.bnd_method_combo = QComboBox()
        self.bnd_method_combo.addItems(["Convex Hull", "Density Contour (KDE)"])
        self.bnd_method_combo.currentIndexChanged.connect(self.redraw)
        blob_layout.addRow("Boundary Method:", self.bnd_method_combo)

        self.kde_level_spin = QDoubleSpinBox()
        self.kde_level_spin.setRange(0.01, 0.95)
        self.kde_level_spin.setValue(0.15)
        self.kde_level_spin.setSingleStep(0.05)
        self.kde_level_spin.valueChanged.connect(self.redraw)
        blob_layout.addRow("KDE Level (Percentile):", self.kde_level_spin)

        self.deg_spin = QSpinBox()
        self.deg_spin.setRange(1, 5)
        self.deg_spin.setValue(3)
        self.deg_spin.valueChanged.connect(self.redraw)
        blob_layout.addRow("Degree (k):", self.deg_spin)

        self.smooth_spin = QDoubleSpinBox()
        self.smooth_spin.setRange(0, 500)
        self.smooth_spin.setValue(2.0)
        self.smooth_spin.setSingleStep(0.5)
        self.smooth_spin.valueChanged.connect(self.redraw)
        blob_layout.addRow("Smoothing (s):", self.smooth_spin)

        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-0.5, 2.0)
        self.offset_spin.setValue(0.15)
        self.offset_spin.setSingleStep(0.05)
        self.offset_spin.valueChanged.connect(self.redraw)
        blob_layout.addRow("Inflate offset:", self.offset_spin)
        left_layout.addWidget(blob_group)

        # Visual Analytics Group
        vis_group = QGroupBox("Visuals & Analytics")
        vis_layout = QFormLayout(vis_group)
        
        self.view_3d_check = QCheckBox("Enable 3D Decision Terrain")
        self.view_3d_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.view_3d_check)

        self.pts_check = QCheckBox("Show data points")
        self.pts_check.setChecked(True)
        self.pts_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.pts_check)

        self.fill_check = QCheckBox("Fill blob area")
        self.fill_check.setChecked(True)
        self.fill_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.fill_check)

        self.centroid_check = QCheckBox("Show Centroids & Area Labels")
        self.centroid_check.setChecked(True)
        self.centroid_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.centroid_check)

        self.intersect_check = QCheckBox("Show Blob Intersections & Overlap")
        self.intersect_check.setChecked(False)
        self.intersect_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.intersect_check)

        self.hull_check = QCheckBox("Show raw boundary (debug)")
        self.hull_check.setChecked(False)
        self.hull_check.stateChanged.connect(self.redraw)
        vis_layout.addRow(self.hull_check)

        left_layout.addWidget(vis_group)

        self.save_img_btn = QPushButton("Save Image (PNG)…")
        self.save_img_btn.clicked.connect(self.save_image)
        left_layout.addWidget(self.save_img_btn)
        
        self.export_csv_btn = QPushButton("Export Blobs to CSV…")
        self.export_csv_btn.clicked.connect(self.export_blobs_csv)
        left_layout.addWidget(self.export_csv_btn)

        left_layout.addStretch()

        # ---------------- Right Canvas & Splitter ----------------------
        right_splitter = QSplitter()
        
        # Top Canvas (Main Viz)
        self.fig_main = Figure(figsize=(8, 6))
        self.canvas_main = FigureCanvas(self.fig_main)
        self.ax_main = self.fig_main.add_subplot(111)
        
        # Bottom Canvas (Analytics Dashboard - Split into 2)
        self.fig_analytics = Figure(figsize=(8, 2.5))
        self.canvas_analytics = FigureCanvas(self.fig_analytics)
        self.ax_analytics1 = self.fig_analytics.add_subplot(121) # Left: Bar/Pie
        self.ax_analytics2 = self.fig_analytics.add_subplot(122) # Right: Confusion Matrix
        
        right_splitter.addWidget(self.canvas_main)
        right_splitter.addWidget(self.canvas_analytics)
        right_splitter.setSizes([600, 200])

        layout.addWidget(left)
        layout.addWidget(right_splitter, stretch=1)

        # Hover tooltip artist
        self.hover_annot = self.ax_main.annotate("", xy=(0,0), xytext=(10,10),
                                                 textcoords="offset points",
                                                 bbox=dict(boxstyle="round", fc="yellow", ec="k", alpha=0.9),
                                                 zorder=10)
        self.hover_annot.set_visible(False)
        self.canvas_main.mpl_connect("motion_notify_event", self._on_hover)

        self.generate_dataset()

    # ------------------------------------------------------------------
    # Data Generation & Loading
    # ------------------------------------------------------------------
    def generate_dataset(self):
        idx = self.ds_combo.currentIndex()
        if idx == 0: self.X, self.y = make_blobs(n_samples=300, centers=3, n_features=2, random_state=42, cluster_std=0.8)
        elif idx == 1: self.X, self.y = make_moons(n_samples=300, noise=0.1, random_state=42)
        elif idx == 2: self.X, self.y = make_circles(n_samples=400, noise=0.05, factor=0.5, random_state=42)
        elif idx == 3: self.X, self.y = make_blobs(n_samples=500, centers=5, n_features=2, random_state=42, cluster_std=0.6)
        elif idx == 4:
            np.random.seed(42)
            self.X = np.random.randn(400, 2) * 1.5
            self.y = np.logical_xor(self.X[:, 0] > 0, self.X[:, 1] > 0).astype(int)
            self.X += np.random.randn(400, 2) * 0.15 
        elif idx == 5:
            digits = load_digits()
            self.X = PCA(n_components=2, random_state=42).fit_transform(digits.data)
            self.y = digits.target
            
        self.X = StandardScaler().fit_transform(self.X)
        self.y = self.y.astype(int)
        self.classifier = None
        self.redraw()

    def load_csv(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load CSV", "", "CSV files (*.csv);;All files (*)")
        if not path: return
        try:
            df = pd.read_csv(path)
            if df.shape[1] < 2: return QMessageBox.warning(self, "Error", "CSV must have >= 2 columns.")
            self.X = df.iloc[:, :2].values.astype(float)
            self.y = df.iloc[:, 2].values.astype(int) if df.shape[1] >= 3 else np.zeros(len(self.X), dtype=int)
            self.X = StandardScaler().fit_transform(self.X)
            self.classifier = None
            self.redraw()
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to load CSV:\n{e}")

    def train_classifier(self):
        if self.X is None or self.y is None: return
        method = self.clf_combo.currentText()
        self.classifier = None
        if method == "KMeans clustering":
            self.classifier = KMeans(n_clusters=self.n_clust_spin.value(), random_state=42, n_init=10)
            self.classifier.fit(self.X)
            self.y = self.classifier.labels_.astype(int)
        elif method == "Logistic Regression":
            self.classifier = LogisticRegression(max_iter=2000)
            self.classifier.fit(self.X, self.y)
        elif method == "SVM (RBF)":
            self.classifier = SVC(kernel="rbf", probability=True)
            self.classifier.fit(self.X, self.y)
        elif method == "Random Forest":
            self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
            self.classifier.fit(self.X, self.y)
        self.redraw()

    # ------------------------------------------------------------------
    # Drawing & Rendering
    # ------------------------------------------------------------------
    def redraw(self):
        self.current_blobs = []
        if self.X is None:
            self.canvas_main.draw()
            self.canvas_analytics.draw()
            return

        self._draw_main_canvas()
        self._draw_analytics_canvas()
        
        self.fig_main.tight_layout()
        self.fig_analytics.tight_layout()
        self.canvas_main.draw()
        self.canvas_analytics.draw()

    def _draw_main_canvas(self):
        self.ax_main.clear()
        self.hover_annot.set_visible(False)
        
        is_3d = self.view_3d_check.isChecked()
        
        # Re-create axes if projection changes
        if is_3d and self.ax_main.name != '3d':
            self.ax_main.remove()
            self.ax_main = self.fig_main.add_subplot(111, projection='3d')
        elif not is_3d and self.ax_main.name != 'rectilinear':
            self.ax_main.remove()
            self.ax_main = self.fig_main.add_subplot(111)
            self.hover_annot = self.ax_main.annotate("", xy=(0,0), xytext=(10,10), textcoords="offset points",
                                                     bbox=dict(boxstyle="round", fc="yellow", ec="k", alpha=0.9), zorder=10)
            self.hover_annot.set_visible(False)

        # 1. Draw 3D Terrain (if enabled)
        if is_3d:
            self._draw_3d_terrain()
        else:
            # 2. Draw Data Points
            if self.pts_check.isChecked():
                self.scatter_artist = self.ax_main.scatter(self.X[:, 0], self.X[:, 1], c=self.y, cmap="tab10", 
                                                           s=30, edgecolors="k", linewidth=0.4, zorder=3, picker=True)
            else:
                self.scatter_artist = None

        # 3. Draw Splines
        if self.mode_combo.currentText() == "Around clusters":
            self._draw_around_clusters(is_3d)
        else:
            self._draw_decision_boundary(is_3d)

        # 4. Draw Intersections (if enabled)
        if self.intersect_check.isChecked() and not is_3d:
            self._draw_intersections()

        self.ax_main.set_title(f"B-Spline Visualizer — {self.ds_combo.currentText()}")
        if not is_3d:
            self.ax_main.set_aspect("equal", adjustable="box")
            self.ax_main.grid(True, alpha=0.2)

    def _draw_3d_terrain(self):
        x_min, x_max = self.X[:, 0].min() - 0.5, self.X[:, 0].max() + 0.5
        y_min, y_max = self.X[:, 1].min() - 0.5, self.X[:, 1].max() + 0.5
        res = 50 
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, res), np.linspace(y_min, y_max, res))
        grid = np.c_[xx.ravel(), yy.ravel()]
        
        Z = None
        if self.classifier is not None:
            if hasattr(self.classifier, "decision_function") and len(np.unique(self.y)) == 2:
                Z = self.classifier.decision_function(grid).reshape(xx.shape)
            elif hasattr(self.classifier, "predict_proba"):
                Z = np.max(self.classifier.predict_proba(grid), axis=1).reshape(xx.shape)
        
        if Z is None:
            kde = gaussian_kde(self.X.T, bw_method=0.3)
            Z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
            
        self.ax_main.plot_surface(xx, yy, Z, cmap='terrain', alpha=0.6, edgecolor='none', zorder=1)
        
        if self.pts_check.isChecked():
            self.ax_main.scatter(self.X[:, 0], self.X[:, 1], np.zeros_like(self.X[:, 0]), 
                                 c=self.y, cmap="tab10", s=20, edgecolors='k', linewidth=0.3, zorder=5)

    def _draw_around_clusters(self, is_3d=False):
        labels = np.unique(self.y)
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(labels), 10)))
        method = "convex_hull" if self.bnd_method_combo.currentText() == "Convex Hull" else "density_kde"

        for i, label in enumerate(labels):
            pts = self.X[self.y == label]
            if len(pts) < 4: continue

            result = compute_blob_around_points(
                pts, method=method, level=self.kde_level_spin.value(),
                degree=self.deg_spin.value(), smoothing=self.smooth_spin.value(),
                offset=self.offset_spin.value(), n_samples=200
            )
            if result is None: continue
            xs, ys, bnd_pts = result
            
            area = calculate_blob_area(xs, ys)
            perim = calculate_blob_perimeter(xs, ys)
            cx, cy = xs.mean(), ys.mean()
            self.current_blobs.append({"label": int(label), "x": xs, "y": ys, "area": area, "perimeter": perim, "cx": cx, "cy": cy})

            color = colors[i % len(colors)]
            
            if is_3d:
                self.ax_main.plot(xs, ys, np.zeros_like(xs), color=color, lw=3, zorder=10)
            else:
                if self.hull_check.isChecked():
                    closed_bnd = np.vstack([bnd_pts, bnd_pts[0]])
                    self.ax_main.plot(closed_bnd[:, 0], closed_bnd[:, 1], "k--", alpha=0.4, lw=1, zorder=2)

                if self.fill_check.isChecked():
                    self.ax_main.fill(xs, ys, color=color, alpha=0.15, zorder=1)
                self.ax_main.plot(xs, ys, color=color, lw=2.5, zorder=2)

                if self.centroid_check.isChecked():
                    self.ax_main.scatter(cx, cy, marker='X', color=color, s=80, edgecolors='black', zorder=5)
                    self.ax_main.text(cx, cy, f" A:{area:.1f}", color="black", fontsize=9, weight='bold', zorder=5)

    def _draw_decision_boundary(self, is_3d=False):
        if self.classifier is None:
            self.ax_main.set_title("Apply a classifier first.")
            return

        blobs = compute_decision_boundary_blobs(
            self.X, self.y, self.classifier, degree=self.deg_spin.value(),
            smoothing=self.smooth_spin.value(), n_samples=200
        )
        for idx, (xs, ys) in enumerate(blobs):
            area = calculate_blob_area(xs, ys)
            perim = calculate_blob_perimeter(xs, ys)
            self.current_blobs.append({"label": idx, "x": xs, "y": ys, "area": area, "perimeter": perim, "cx": xs.mean(), "cy": ys.mean()})
            
            if is_3d:
                self.ax_main.plot(xs, ys, np.zeros_like(xs), "k-", lw=3, zorder=10)
            else:
                if self.fill_check.isChecked():
                    self.ax_main.fill(xs, ys, color="black", alpha=0.05, zorder=2)
                self.ax_main.plot(xs, ys, "k-", lw=2.5, zorder=4)

    def _draw_intersections(self):
        """Calculate and visualize overlapping areas and crossing points between blobs."""
        if len(self.current_blobs) < 2: return
        
        polys = []
        for blob in self.current_blobs:
            # Create Shapely polygon. make_valid fixes self-intersecting splines
            poly = make_valid(Polygon(np.column_stack([blob["x"], blob["y"]])))
            polys.append(poly)
            
        total_overlap = 0.0
        # Check every pair of polygons
        for i in range(len(polys)):
            for j in range(i + 1, len(polys)):
                poly1, poly2 = polys[i], polys[j]
                if not poly1.intersects(poly2): continue
                
                intersection = poly1.intersection(poly2)
                
                # If intersection is a polygon (overlap area)
                if intersection.geom_type in ['Polygon', 'MultiPolygon']:
                    if intersection.geom_type == 'Polygon':
                        overlaps = [intersection]
                    else:
                        overlaps = list(intersection.geoms)
                        
                    for ov in overlaps:
                        x, y = ov.exterior.xy
                        self.ax_main.fill(x, y, color="red", alpha=0.4, zorder=6)
                        total_overlap += ov.area
                        
                # If intersection is points or lines (crossing boundaries)
                elif intersection.geom_type in ['Point', 'MultiPoint']:
                    if intersection.geom_type == 'Point':
                        points = [intersection]
                    else:
                        points = list(intersection.geoms)
                    for pt in points:
                        self.ax_main.scatter(pt.x, pt.y, marker='*', color='red', s=150, edgecolors='black', zorder=7, linewidths=1)

        # Store overlap metric
        if self.current_blobs:
            self.current_blobs[0]["total_overlap"] = total_overlap

    def _draw_analytics_canvas(self):
        """Draws the dual analytics dashboard at the bottom."""
        self.ax_analytics1.clear()
        self.ax_analytics2.clear()
        
        # Left Dashboard: Importances / Geometry Metrics
        if self.current_blobs:
            total_perim = sum(b["perimeter"] for b in self.current_blobs)
            total_overlap = self.current_blobs[0].get("total_overlap", 0.0)
            
            labels = ["Total\nPerimeter", "Total\nOverlap Area"]
            values = [total_perim, total_overlap]
            colors = ['#1f77b4', '#d62728']
            
            # Add Silhouette Score if KMeans
            if isinstance(self.classifier, KMeans) and len(np.unique(self.y)) > 1:
                sil_score = silhouette_score(self.X, self.y)
                labels.append("Silhouette\nScore")
                values.append(sil_score)
                colors.append('#2ca02c')
                
            bars = self.ax_analytics1.bar(labels, values, color=colors)
            self.ax_analytics1.set_title("Geometry & Clustering Metrics", fontsize=10)
            self.ax_analytics1.grid(True, axis='y', alpha=0.3)
            for bar in bars:
                yval = bar.get_height()
                self.ax_analytics1.text(bar.get_x() + bar.get_width()/2, yval, f"{yval:.3f}",
                                        ha='center', va='bottom', fontsize=9, weight='bold')
        else:
            self.ax_analytics1.text(0.5, 0.5, "No blobs generated", ha='center', va='center', 
                                    transform=self.ax_analytics1.transAxes, color='gray')
            self.ax_analytics1.set_xticks([])
            self.ax_analytics1.set_yticks([])

        # Right Dashboard: Confusion Matrix / Cluster Pie
        if self.classifier is not None and not isinstance(self.classifier, KMeans):
            # Supervised: Confusion Matrix
            y_pred = self.classifier.predict(self.X)
            cm = confusion_matrix(self.y, y_pred)
            classes = np.unique(self.y)
            
            self.ax_analytics2.imshow(cm, interpolation='nearest', cmap='Blues')
            self.ax_analytics2.set_title(f"Confusion Matrix ({self.clf_combo.currentText()})", fontsize=10)
            self.ax_analytics2.set_xticks(np.arange(cm.shape[1]))
            self.ax_analytics2.set_yticks(np.arange(cm.shape[0]))
            self.ax_analytics2.set_xticklabels(classes)
            self.ax_analytics2.set_yticklabels(classes)
            self.ax_analytics2.set_xlabel('Predicted')
            self.ax_analytics2.set_ylabel('True')
            
            # Add text annotations
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    self.ax_analytics2.text(j, i, format(cm[i, j], 'd'),
                                            ha="center", va="center",
                                            color="white" if cm[i, j] > thresh else "black", fontsize=9)
                    
        elif isinstance(self.classifier, KMeans):
            # Unsupervised: Cluster Population Pie Chart
            unique, counts = np.unique(self.y, return_counts=True)
            self.ax_analytics2.pie(counts, labels=[f"Cluster {u}" for u in unique], autopct='%1.1f%%',
                                   colors=plt.cm.tab10(np.linspace(0, 1, len(unique))))
            self.ax_analytics2.set_title("Cluster Population Distribution", fontsize=10)
        else:
            self.ax_analytics2.text(0.5, 0.5, "Apply a Classifier to view Analytics", ha='center', va='center', 
                                    transform=self.ax_analytics2.transAxes, color='gray')
            self.ax_analytics2.set_xticks([])
            self.ax_analytics2.set_yticks([])

    # ------------------------------------------------------------------
    # Interactivity (Hover Tooltips - 2D only)
    # ------------------------------------------------------------------
    def _on_hover(self, event):
        if not event.inaxes or self.scatter_artist is None or self.ax_main.name == '3d':
            if self.hover_annot.get_visible():
                self.hover_annot.set_visible(False)
                self.canvas_main.draw_idle()
            return
        
        cont, ind = self.scatter_artist.contains(event)
        if cont:
            idx = ind["ind"][0]
            x_val, y_val = self.X[idx]
            label = self.y[idx]
            self.hover_annot.xy = (x_val, y_val)
            self.hover_annot.set_text(f"X: {x_val:.2f}\nY: {y_val:.2f}\nClass: {label}")
            self.hover_annot.set_visible(True)
            self.canvas_main.draw_idle()
        else:
            if self.hover_annot.get_visible():
                self.hover_annot.set_visible(False)
                self.canvas_main.draw_idle()

    # ------------------------------------------------------------------
    # Exporting
    # ------------------------------------------------------------------
    def save_image(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Image", "bspline_visual.png", "PNG files (*.png)")
        if path:
            self.fig_main.savefig(path, dpi=150, bbox_inches="tight")
            QMessageBox.information(self, "Saved", f"Image saved to:\n{path}")

    def export_blobs_csv(self):
        if not self.current_blobs:
            return QMessageBox.warning(self, "No Data", "No blobs found to export.")
        path, _ = QFileDialog.getSaveFileName(self, "Export Blobs", "bspline_curves.csv", "CSV files (*.csv)")
        if not path: return
        
        dfs = []
        for blob in self.current_blobs:
            dfs.append(pd.DataFrame({
                "blob_id": blob["label"], "area": blob["area"], "perimeter": blob["perimeter"],
                "u_param": np.linspace(0, 1, len(blob["x"])),
                "x": blob["x"], "y": blob["y"]
            }))
        try:
            pd.concat(dfs, ignore_index=True).to_csv(path, index=False)
            QMessageBox.information(self, "Exported", f"Curves exported to:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Failed to save CSV:\n{e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = BSplineBlobApp()
    window.show()
    sys.exit(app.exec())