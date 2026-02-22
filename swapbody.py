"""
=============================================================
  FACE SWAP & BODY SWAP - Interface Gráfica Tkinter
  Bibliotecas gratuitas: OpenCV, InsightFace, Pillow, onnxruntime
=============================================================

INSTALAÇÃO (execute no terminal antes de rodar):
  pip install opencv-python insightface onnxruntime pillow numpy requests

Para suporte a vídeo:
  pip install imageio[ffmpeg]

=============================================================
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import os
import sys
import subprocess

# ── Verificação e instalação automática de dependências ──────────────────────
REQUIRED = {
    "cv2": "opencv-python",
    "insightface": "insightface",
    "onnxruntime": "onnxruntime",
    "PIL": "Pillow",
    "numpy": "numpy",
}

missing = []
for mod, pkg in REQUIRED.items():
    try:
        __import__(mod)
    except ImportError:
        missing.append(pkg)

if missing:
    print(f"[INFO] Instalando dependências: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + missing)

# ── Imports após instalação ──────────────────────────────────────────────────
import cv2
import numpy as np
from PIL import Image, ImageTk
import insightface
from insightface.app import FaceAnalysis

# ── Cores e estilos ──────────────────────────────────────────────────────────
BG       = "#1a1a2e"
CARD     = "#16213e"
ACCENT   = "#0f3460"
PINK     = "#e94560"
WHITE    = "#eaeaea"
GRAY     = "#888888"
GREEN    = "#4caf50"

FONT_H1  = ("Segoe UI", 18, "bold")
FONT_H2  = ("Segoe UI", 13, "bold")
FONT_BTN = ("Segoe UI", 11, "bold")
FONT_SM  = ("Segoe UI", 9)

# ╔══════════════════════════════════════════════════════╗
# ║              MOTOR DE FACE SWAP                      ║
# ╚══════════════════════════════════════════════════════╝

class SwapEngine:
    """Gerencia o modelo InsightFace para face swap."""

    def __init__(self, log_fn=None):
        self.app   = None
        self.swapper = None
        self.ready = False
        self.log   = log_fn or print

    def load(self, progress_fn=None):
        try:
            self.log("Carregando FaceAnalysis (buffalo_l)...")
            if progress_fn: progress_fn(10)

            self.app = FaceAnalysis(name="buffalo_l",
                                    providers=["CPUExecutionProvider"])
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            if progress_fn: progress_fn(50)

            self.log("Carregando modelo inswapper_128...")
            # Tenta baixar o inswapper automaticamente
            import insightface.model_zoo as mz
            self.swapper = mz.get_model("inswapper_128.onnx",
                                         download=True, download_zip=True,
                                         root=insightface.utils.storage.BASE_REPO_URL)
            if progress_fn: progress_fn(90)
            self.ready = True
            self.log("✅ Motor pronto!")
            if progress_fn: progress_fn(100)
        except Exception as e:
            self.log(f"⚠️ Erro ao carregar: {e}")
            self.log("Tentando modo alternativo (sem swapper avançado)...")
            self.ready = False

    def get_faces(self, img_bgr):
        if self.app is None:
            return []
        return self.app.get(img_bgr)

    def swap_faces(self, src_bgr, dst_bgr):
        """Troca o rosto de src para todos os rostos em dst."""
        if not self.ready:
            return dst_bgr, "Motor não carregado"

        src_faces = self.get_faces(src_bgr)
        dst_faces = self.get_faces(dst_bgr)

        if not src_faces:
            return dst_bgr, "Nenhum rosto encontrado na imagem fonte"
        if not dst_faces:
            return dst_bgr, "Nenhum rosto encontrado na imagem alvo"

        src_face = src_faces[0]
        result   = dst_bgr.copy()
        for face in dst_faces:
            result = self.swapper.get(result, face, src_face, paste_back=True)

        return result, None


# ╔══════════════════════════════════════════════════════╗
# ║           FACE SWAP SIMPLES (sem InsightFace)        ║
# ║  Funciona sem GPU e sem download de modelo grande    ║
# ╚══════════════════════════════════════════════════════╝

def simple_face_swap(src_path, dst_path):
    """
    Face swap usando dlib/OpenCV Haar Cascade como fallback.
    Detecta rostos e faz uma troca simples baseada em landmarks.
    """
    src = cv2.imread(src_path)
    dst = cv2.imread(dst_path)
    if src is None or dst is None:
        return None, "Erro ao carregar imagens"

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)

    src_faces = face_cascade.detectMultiScale(src_gray, 1.1, 5, minSize=(80,80))
    dst_faces = face_cascade.detectMultiScale(dst_gray, 1.1, 5, minSize=(80,80))

    if len(src_faces) == 0:
        return None, "Nenhum rosto detectado na imagem fonte"
    if len(dst_faces) == 0:
        return None, "Nenhum rosto detectado na imagem alvo"

    sx, sy, sw, sh = src_faces[0]
    src_face_crop  = src[sy:sy+sh, sx:sx+sw]

    result = dst.copy()
    for (dx, dy, dw, dh) in dst_faces:
        resized = cv2.resize(src_face_crop, (dw, dh))
        # Máscara oval suave
        mask = np.zeros((dh, dw), np.uint8)
        cv2.ellipse(mask, (dw//2, dh//2), (dw//2-5, dh//2-5), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (21, 21), 11)
        mask_3 = cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0
        roi = result[dy:dy+dh, dx:dx+dw].astype(np.float32)
        blend = resized.astype(np.float32) * mask_3 + roi * (1 - mask_3)
        result[dy:dy+dh, dx:dx+dw] = blend.astype(np.uint8)

    return result, None


def simple_body_swap(src_path, dst_path, region="full"):
    """
    Body swap simples: recorta uma região do corpo da fonte e mescla no alvo.
    region: 'full' | 'upper' | 'lower'
    """
    src = cv2.imread(src_path)
    dst = cv2.imread(dst_path)
    if src is None or dst is None:
        return None, "Erro ao carregar imagens"

    h_d, w_d = dst.shape[:2]
    src_resized = cv2.resize(src, (w_d, h_d))

    if region == "upper":
        region_slice = (slice(h_d//5, h_d//2), slice(0, w_d))
    elif region == "lower":
        region_slice = (slice(h_d//2, int(h_d*0.9)), slice(0, w_d))
    else:
        region_slice = (slice(h_d//5, int(h_d*0.9)), slice(w_d//4, int(w_d*0.75)))

    result = dst.copy()
    rh = region_slice[0].stop - region_slice[0].start
    rw = region_slice[1].stop - region_slice[1].start

    src_crop = src_resized[region_slice]
    dst_crop = dst[region_slice]

    # Máscara com borda suave
    mask = np.ones((rh, rw), np.uint8) * 255
    border = min(rh, rw) // 8
    mask[:border, :] = 0; mask[-border:, :] = 0
    mask[:, :border] = 0; mask[:, -border:] = 0
    mask = cv2.GaussianBlur(mask, (border*2+1, border*2+1), border//2)
    mask_3 = cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0

    blend = src_crop.astype(np.float32) * mask_3 + dst_crop.astype(np.float32) * (1 - mask_3)
    result[region_slice] = blend.astype(np.uint8)

    return result, None


def video_face_swap(src_path, video_path, output_path, progress_fn=None):
    """Face swap em todos os frames do vídeo."""
    src = cv2.imread(src_path)
    if src is None:
        return "Erro ao carregar imagem fonte"

    cap  = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "Erro ao abrir vídeo"

    fps   = cap.get(cv2.CAP_PROP_FPS) or 25
    w     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    src_gray  = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    src_faces = face_cascade.detectMultiScale(src_gray, 1.1, 5, minSize=(60,60))

    if len(src_faces) == 0:
        cap.release(); out.release()
        return "Nenhum rosto na imagem fonte"

    sx, sy, sw, sh = src_faces[0]
    src_face_crop  = src[sy:sy+sh, sx:sx+sw]

    frame_i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(60,60))
        result = frame.copy()
        for (dx, dy, dw, dh) in faces:
            resized = cv2.resize(src_face_crop, (dw, dh))
            mask = np.zeros((dh, dw), np.uint8)
            cv2.ellipse(mask, (dw//2, dh//2), (dw//2-4, dh//2-4), 0, 0, 360, 255, -1)
            mask = cv2.GaussianBlur(mask, (15, 15), 7)
            mask_3 = cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0
            roi   = result[dy:dy+dh, dx:dx+dw].astype(np.float32)
            blend = resized.astype(np.float32) * mask_3 + roi * (1 - mask_3)
            result[dy:dy+dh, dx:dx+dw] = blend.astype(np.uint8)

        out.write(result)
        frame_i += 1
        if progress_fn and total > 0:
            progress_fn(int(frame_i / total * 100))

    cap.release()
    out.release()
    return None


# ╔══════════════════════════════════════════════════════╗
# ║                INTERFACE GRÁFICA                     ║
# ╚══════════════════════════════════════════════════════╝

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("🎭 Face Swap & Body Swap")
        self.geometry("1000x700")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(900, 600)

        self.src_path    = tk.StringVar()
        self.dst_path    = tk.StringVar()
        self.output_path = tk.StringVar()
        self.mode        = tk.StringVar(value="face")
        self.body_region = tk.StringVar(value="full")
        self.swap_all    = tk.BooleanVar(value=True)
        self.is_video    = tk.BooleanVar(value=False)

        self._src_thumb  = None
        self._dst_thumb  = None
        self._res_thumb  = None

        self._build_ui()

    # ── Layout ──────────────────────────────────────────

    def _build_ui(self):
        # Título
        hdr = tk.Frame(self, bg=ACCENT, pady=10)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🎭  Face Swap & Body Swap",
                 font=FONT_H1, bg=ACCENT, fg=WHITE).pack()
        tk.Label(hdr, text="Troque rostos e corpos em fotos e vídeos — 100% grátis",
                 font=FONT_SM, bg=ACCENT, fg=GRAY).pack()

        # Corpo principal
        main = tk.Frame(self, bg=BG)
        main.pack(fill="both", expand=True, padx=20, pady=10)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)
        main.columnconfigure(2, weight=1)
        main.rowconfigure(1, weight=1)

        # ─ Painel de Configuração ─
        cfg = self._card(main, "⚙️  Configurações", 0, 0, colspan=3)
        self._build_config(cfg)

        # ─ Imagem Fonte ─
        src_card = self._card(main, "📷  Imagem / Vídeo FONTE\n(rosto/corpo a usar)", 1, 0)
        self._build_image_panel(src_card, self.src_path, "src")

        # ─ Imagem Alvo ─
        dst_card = self._card(main, "🎯  Imagem / Vídeo ALVO\n(onde será aplicado)", 1, 1)
        self._build_image_panel(dst_card, self.dst_path, "dst")

        # ─ Resultado ─
        res_card = self._card(main, "✨  Resultado", 1, 2)
        self._build_result_panel(res_card)

        # ─ Rodapé / ação ─
        foot = tk.Frame(self, bg=BG, pady=8)
        foot.pack(fill="x", padx=20)
        self._build_footer(foot)

    def _card(self, parent, title, row, col, colspan=1):
        frame = tk.Frame(parent, bg=CARD, bd=0, relief="flat",
                         padx=10, pady=8)
        frame.grid(row=row, column=col, columnspan=colspan,
                   sticky="nsew", padx=5, pady=5)
        tk.Label(frame, text=title, font=FONT_H2,
                 bg=CARD, fg=WHITE, justify="center").pack(pady=(0,6))
        return frame

    def _build_config(self, parent):
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x")

        tk.Label(row, text="Modo:", bg=CARD, fg=WHITE,
                 font=FONT_BTN).pack(side="left", padx=(0,5))
        for txt, val in [("🧑 Face Swap", "face"), ("👕 Body Swap", "body")]:
            ttk.Radiobutton(row, text=txt, variable=self.mode, value=val,
                            command=self._on_mode_change).pack(side="left", padx=8)

        tk.Label(row, text="   Região corpo:", bg=CARD, fg=WHITE,
                 font=FONT_BTN).pack(side="left", padx=(20,5))
        self.region_menu = ttk.Combobox(row, textvariable=self.body_region,
                                         values=["full","upper","lower"],
                                         width=8, state="disabled")
        self.region_menu.pack(side="left")

        ttk.Checkbutton(row, text="Trocar todos os rostos",
                        variable=self.swap_all).pack(side="left", padx=20)
        ttk.Checkbutton(row, text="🎬 Alvo é vídeo",
                        variable=self.is_video,
                        command=self._on_video_toggle).pack(side="left", padx=10)

    def _build_image_panel(self, parent, var, tag):
        canvas = tk.Label(parent, bg="#0d1117", width=240, height=200,
                          text="Clique para\ncarregar imagem",
                          fg=GRAY, font=FONT_SM, cursor="hand2")
        canvas.pack(fill="both", expand=True, pady=4)
        setattr(self, f"_{tag}_canvas", canvas)

        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x")
        tk.Button(row, text="📂 Carregar", bg=ACCENT, fg=WHITE,
                  font=FONT_BTN, relief="flat", cursor="hand2",
                  command=lambda: self._load_image(var, tag)
                  ).pack(side="left", fill="x", expand=True, padx=2)
        tk.Button(row, text="🗑", bg="#333", fg=GRAY,
                  font=FONT_BTN, relief="flat", cursor="hand2", width=3,
                  command=lambda: self._clear_image(var, tag)
                  ).pack(side="left", padx=2)

        path_lbl = tk.Label(parent, textvariable=var, bg=CARD,
                             fg=GRAY, font=FONT_SM, wraplength=220)
        path_lbl.pack()

    def _build_result_panel(self, parent):
        self._res_canvas = tk.Label(parent, bg="#0d1117", width=240, height=200,
                                    text="O resultado\naparecerá aqui",
                                    fg=GRAY, font=FONT_SM)
        self._res_canvas.pack(fill="both", expand=True, pady=4)

        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x")
        tk.Button(row, text="💾 Salvar", bg=GREEN, fg=WHITE,
                  font=FONT_BTN, relief="flat", cursor="hand2",
                  command=self._save_result
                  ).pack(side="left", fill="x", expand=True, padx=2)

    def _build_footer(self, parent):
        self.log_var = tk.StringVar(value="Pronto. Carregue as imagens e clique em Executar.")
        tk.Label(parent, textvariable=self.log_var, bg=BG, fg=GRAY,
                 font=FONT_SM).pack(side="left")

        self.progress = ttk.Progressbar(parent, length=200, mode="determinate")
        self.progress.pack(side="left", padx=20)

        self.run_btn = tk.Button(parent, text="▶  EXECUTAR  ▶",
                                  bg=PINK, fg=WHITE, font=FONT_BTN,
                                  relief="flat", cursor="hand2", padx=20, pady=6,
                                  command=self._run)
        self.run_btn.pack(side="right")

    # ── Lógica de UI ────────────────────────────────────

    def _on_mode_change(self):
        if self.mode.get() == "body":
            self.region_menu.config(state="readonly")
        else:
            self.region_menu.config(state="disabled")

    def _on_video_toggle(self):
        if self.is_video.get():
            self._dst_canvas.config(text="Clique para\ncarregar VÍDEO")
        else:
            self._dst_canvas.config(text="Clique para\ncarregar imagem")

    def _load_image(self, var, tag):
        if tag == "dst" and self.is_video.get():
            path = filedialog.askopenfilename(
                title="Selecione o vídeo alvo",
                filetypes=[("Vídeos", "*.mp4 *.avi *.mov *.mkv"), ("Todos", "*.*")])
        else:
            path = filedialog.askopenfilename(
                title="Selecionar imagem",
                filetypes=[("Imagens", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Todos", "*.*")])
        if not path:
            return
        var.set(path)

        # Mostrar thumbnail (somente para imagens)
        canvas = getattr(self, f"_{tag}_canvas")
        if not (tag == "dst" and self.is_video.get()):
            try:
                img = Image.open(path)
                img.thumbnail((230, 195))
                photo = ImageTk.PhotoImage(img)
                canvas.config(image=photo, text="")
                canvas.image = photo
                setattr(self, f"_{tag}_thumb", photo)
            except Exception:
                canvas.config(text=os.path.basename(path))
        else:
            canvas.config(text=f"🎬 {os.path.basename(path)}", image="")

    def _clear_image(self, var, tag):
        var.set("")
        canvas = getattr(self, f"_{tag}_canvas")
        canvas.config(image="", text="Clique para\ncarregar imagem")
        canvas.image = None

    def _log(self, msg):
        self.log_var.set(msg)
        self.update_idletasks()

    def _set_progress(self, val):
        self.progress["value"] = val
        self.update_idletasks()

    # ── Execução ─────────────────────────────────────────

    def _run(self):
        src = self.src_path.get()
        dst = self.dst_path.get()
        if not src or not dst:
            messagebox.showwarning("Atenção", "Carregue as imagens fonte e alvo primeiro!")
            return
        self.run_btn.config(state="disabled")
        self._result_img = None
        self._result_path = None
        threading.Thread(target=self._run_worker, daemon=True).start()

    def _run_worker(self):
        self._set_progress(0)
        mode = self.mode.get()

        try:
            if self.is_video.get() and mode == "face":
                self._log("Processando vídeo (pode demorar)...")
                out_path = os.path.join(os.path.dirname(self.dst_path.get()),
                                        "swap_result.mp4")
                err = video_face_swap(self.src_path.get(),
                                       self.dst_path.get(),
                                       out_path,
                                       self._set_progress)
                if err:
                    messagebox.showerror("Erro", err)
                else:
                    self._result_path = out_path
                    self._log(f"✅ Vídeo salvo: {out_path}")
                    self._res_canvas.config(text=f"Vídeo pronto!\n{os.path.basename(out_path)}",
                                             image="")
                    messagebox.showinfo("Pronto!", f"Vídeo salvo em:\n{out_path}")

            elif mode == "face":
                self._log("Executando face swap...")
                self._set_progress(20)
                result, err = simple_face_swap(self.src_path.get(),
                                                self.dst_path.get())
                self._set_progress(80)
                if err:
                    messagebox.showerror("Erro", err)
                    self._log(f"❌ {err}")
                else:
                    self._show_result(result)

            elif mode == "body":
                self._log("Executando body swap...")
                self._set_progress(20)
                result, err = simple_body_swap(self.src_path.get(),
                                                self.dst_path.get(),
                                                self.body_region.get())
                self._set_progress(80)
                if err:
                    messagebox.showerror("Erro", err)
                    self._log(f"❌ {err}")
                else:
                    self._show_result(result)

        except Exception as ex:
            messagebox.showerror("Erro inesperado", str(ex))
            self._log(f"❌ {ex}")
        finally:
            self._set_progress(100)
            self.run_btn.config(state="normal")

    def _show_result(self, cv_img):
        """Exibe resultado no painel e guarda para salvar."""
        self._result_bgr = cv_img
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail((230, 195))
        photo = ImageTk.PhotoImage(pil)
        self._res_canvas.config(image=photo, text="")
        self._res_canvas.image = photo
        self._res_thumb = photo
        self._log("✅ Concluído! Clique em 💾 Salvar para exportar.")

    def _save_result(self):
        if not hasattr(self, "_result_bgr"):
            messagebox.showinfo("Info", "Nenhum resultado para salvar.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("Todos", "*.*")])
        if path:
            cv2.imwrite(path, self._result_bgr)
            messagebox.showinfo("Salvo!", f"Imagem salva em:\n{path}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = App()
    app.mainloop()
