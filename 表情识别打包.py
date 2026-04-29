import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import sys
import numpy as np
from PIL import Image, ImageTk, ImageOps
import cv2
from datetime import datetime
import winsound
import onnxruntime as ort

# ===================== 全局配置 =====================
# 表情标签映射（与训练时保持一致）
EMOTION_MAP = {
    0: "愤怒",
    1: "恐惧",
    2: "快乐",
    3: "悲伤",
    4: "惊讶",
    5: "中性"
}
# 负面情绪列表（可根据需求调整）
NEGATIVE_EMOTIONS = ["愤怒", "恐惧", "悲伤"]
# ONNX模型文件路径（打包时自动适配资源路径）
MODEL_NAME = "model_final.onnx"
# 图像目标尺寸（与训练一致：48×48灰度图）
TARGET_SIZE = (48, 48)
# 表情保存目标文件夹（打包后也可正常访问，用户目录下创建，避免权限问题）
SAVE_FOLDER = r"E:\表情识别捕获"
# 捕获间隔（毫秒），1分钟=60000毫秒
CAPTURE_INTERVAL = 60000
# 提醒音配置（频率1000Hz，时长1500ms，醒目不刺耳）
ALERT_FREQUENCY = 1000
ALERT_DURATION = 1500

# ===================== 路径适配（打包专用） =====================
def get_resource_path(relative_path):
    try:
        # PyInstaller 创建的临时文件夹（打包后会自动解压资源到这里）
        base_path = sys._MEIPASS
    except Exception:
        # 开发环境下的路径（当前脚本所在目录）
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# ===================== 滚动框架类=====================
class ScrolledFrame(ttk.Frame):
    """带垂直滚动条的框架，支持鼠标滚轮滚动"""
    def __init__(self, parent, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        
        # 创建垂直滚动条
        self.vscrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL)
        self.vscrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 创建Canvas作为滚动容器
        self.canvas = tk.Canvas(self, yscrollcommand=self.vscrollbar.set, bg="white")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 绑定滚动条和Canvas
        self.vscrollbar.config(command=self.canvas.yview)
        
        # 创建内部框架（放置实际内容）
        self.inner_frame = ttk.Frame(self.canvas)
        self.canvas_window = self.canvas.create_window(
            (0, 0), window=self.inner_frame, anchor="nw"
        )
        
        # 绑定事件：调整Canvas尺寸、响应滚轮
        self.inner_frame.bind("<Configure>", self.on_inner_frame_configure)
        self.canvas.bind("<Configure>", self.on_canvas_configure)
        self.canvas.bind_all("<MouseWheel>", self.on_mouse_wheel)
        self.canvas.bind_all("<Button-4>", self.on_mouse_wheel)
        self.canvas.bind_all("<Button-5>", self.on_mouse_wheel)
        
        # 初始化滚动区域
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
    
    def on_inner_frame_configure(self, event):
        """内部框架尺寸变化时，更新滚动区域"""
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
    
    def on_canvas_configure(self, event):
        """Canvas尺寸变化时，调整内部框架宽度"""
        canvas_width = event.width
        self.canvas.itemconfig(self.canvas_window, width=canvas_width)
    
    def on_mouse_wheel(self, event):
        """响应鼠标滚轮事件"""
        if event.delta:
            self.canvas.yview_scroll(int(-event.delta / 120), "units")
        else:
            if event.num == 4:
                self.canvas.yview_scroll(-1, "units")
            elif event.num == 5:
                self.canvas.yview_scroll(1, "units")

# ===================== 核心函数=====================
def load_model():
    """加载ONNX表情识别模型（替换原Keras的model.h5加载逻辑）"""
    try:
        model_path = get_resource_path(MODEL_NAME)
        # 设置ONNX运行参数（强制CPU推理，避免GPU依赖，提升兼容性）
        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        # 加载ONNX模型
        model = ort.InferenceSession(
            model_path,
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )
        print("✅ ONNX模型加载成功！路径：", model_path)
        return model
    except FileNotFoundError:
        messagebox.showerror("错误", f"未找到ONNX模型文件：{model_path}\n请确认文件与程序同目录！")
        return None
    except Exception as e:
        messagebox.showerror("模型加载失败", f"错误信息：{str(e)}")
        return None

def preprocess_image(image_path):
    """
    图像预处理（与训练时保持一致）
    步骤：读取图片 → 转为灰度 → 调整尺寸 → 归一化 → 适配ONNX模型输入格式
    """
    try:
        # 1. 读取图片并转为灰度图
        img = Image.open(image_path).convert("L")
        # 2. 调整尺寸（保持比例，填充黑边）
        img = ImageOps.fit(img, TARGET_SIZE, Image.Resampling.LANCZOS)
        # 3. 转为numpy数组并归一化
        img_array = np.array(img).astype('float32') / 255.0
        # 4. 扩展维度：(48,48) → (1,48,48,1)（适配ONNX模型输入）
        img_array = np.expand_dims(img_array, axis=0)
        img_array = np.expand_dims(img_array, axis=-1)
        return img_array, img
    except Exception as e:
        messagebox.showerror("图像预处理失败", f"错误信息：{str(e)}")
        return None, None

def recognize_emotion(model, image_path):
    """执行表情识别（ONNX版），返回识别结果和置信度"""
    # 预处理图像
    img_array, gray_img = preprocess_image(image_path)
    if img_array is None:
        return None, None, None
    
    try:
        # ONNX模型预测（获取输入输出名称）
        input_name = model.get_inputs()[0].name
        output_name = model.get_outputs()[0].name
        pred_probs = model.run([output_name], {input_name: img_array})[0][0]
        
        # 获取最高概率的标签索引和置信度
        pred_idx = np.argmax(pred_probs)
        pred_emotion = EMOTION_MAP[pred_idx]
        pred_confidence = pred_probs[pred_idx] * 100  # 转为百分比
        
        # 返回结果：识别的表情、置信度（保留2位小数）、所有类别概率
        return pred_emotion, round(pred_confidence, 2), pred_probs
    except Exception as e:
        messagebox.showerror("识别失败", f"错误信息：{str(e)}")
        return None, None, None

def create_save_folder():
    """创建表情保存文件夹（不存在则创建）"""
    if not os.path.exists(SAVE_FOLDER):
        try:
            os.makedirs(SAVE_FOLDER)
            print(f"📁 文件夹创建成功：{SAVE_FOLDER}")
        except Exception as e:
            messagebox.showerror("文件夹创建失败", f"错误信息：{str(e)}")
            return False
    return True

def capture_emotion_to_png():
    """捕获摄像头画面，保存为PNG到指定文件夹（文件名=时间戳），返回保存路径"""
    # 先确认文件夹存在
    if not create_save_folder():
        return None
    
    # 调用前置摄像头（一般0为默认/前置摄像头）
    cap = cv2.VideoCapture(0)
    # 解决Windows摄像头黑框/分辨率问题
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        messagebox.showerror("摄像头调用失败", "无法打开前置摄像头，请检查摄像头是否正常可用！")
        return None
    
    save_path = None
    try:
        # 捕获一帧画面
        ret, frame = cap.read()
        if not ret:
            messagebox.showwarning("捕获失败", "无法从摄像头读取画面！")
            return None
        
        # 转换颜色空间（cv2默认BGR，PIL默认RGB）
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 生成时间戳文件名（避免重名，格式：年-月-日_时-分-秒.png）
        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = os.path.join(SAVE_FOLDER, f"{time_str}.png")
        
        # 保存为PNG文件
        img_pil = Image.fromarray(frame_rgb)
        img_pil.save(save_path, format="PNG")
        print(f"📸 表情捕获成功，保存至：{save_path}")
    except Exception as e:
        messagebox.showerror("保存失败", f"错误信息：{str(e)}")
    finally:
        # 释放摄像头资源（必须执行，否则会占用摄像头）
        cap.release()
    
    return save_path

def play_negative_alert():
    """仅播放负面情绪提示音（移除弹窗，纯声音提醒）"""
    try:
        # Windows系统提示音，跨平台可扩展
        winsound.Beep(ALERT_FREQUENCY, ALERT_DURATION)
        print("🔔 负面情绪提示音播放成功")
    except Exception as e:
        print(f"🔔 提示音播放失败（非Windows系统可能不支持）：{str(e)}")

def auto_recognize_after_capture(model, image_path, root, status_bar):
    """捕获图片后自动识别，仅播放负面情绪提示音，更新状态栏"""
    if not model or not image_path:
        return
    
    # 执行表情识别
    pred_emotion, pred_confidence, _ = recognize_emotion(model, image_path)
    if pred_emotion is None:
        status_bar.config(text="状态：捕获图片识别失败")
        return
    
    # 更新状态栏
    status_bar.config(text=f"状态：已自动识别 - {pred_emotion}（置信度：{pred_confidence}%）")
    print(f"🤖 自动识别结果：{pred_emotion}（置信度：{pred_confidence}%）")
    
    # 判断是否为负面情绪，若是则仅播放声音提醒
    if pred_emotion in NEGATIVE_EMOTIONS:
        play_negative_alert()
        print(f"⚠️ 检测到负面情绪：{pred_emotion}，已播放提醒音")
    else:
        # 正面/中性情绪，仅日志记录
        print(f"😊 当前情绪状态良好：{pred_emotion}")

# ===================== GUI界面 =====================
class EmotionRecognitionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("面部表情识别工具")
        self.root.geometry("1000x750")
        self.root.minsize(800, 600)  
        self.root.resizable(True, True)
        
        # 初始化变量
        self.model = None
        self.selected_image_path = None
        self.capture_timer = None
        self.gray_img = None
        
        # 加载模型+创建保存文件夹
        self.load_model_at_start()
        create_save_folder()
        
        # 配置ttk样式，提升UI质感
        self.style = ttk.Style(self.root)
        self.style.configure("TButton", font=("SimHei", 10))
        self.style.configure("TLabel", font=("SimHei", 10))
        self.style.configure("TLabelframe", font=("SimHei", 11, "bold"))
        self.style.configure("Treeview.Heading", font=("SimHei", 10, "bold"))
        self.style.configure("Delete.TButton", font=("SimHei", 10), foreground="#D32F2F")
        
        # 创建界面组件
        self.create_widgets()
    
    def load_model_at_start(self):
        """程序启动时加载ONNX模型"""
        self.model = load_model()
    
    def create_widgets(self):
        """创建优化后的实用工具风格UI组件"""
        # 1. 顶部功能按钮区域
        top_frame = ttk.Frame(self.root, padding="15 10 15 10")
        top_frame.pack(fill=tk.X, anchor=tk.N)
        
        # 第一排按钮（捕获控制）
        self.start_capture_btn = ttk.Button(
            top_frame, text="开启定时捕获（每1分钟·自动识别）", 
            command=self.start_capture, width=30
        )
        self.start_capture_btn.grid(row=0, column=0, padx=8, pady=5)
        
        self.stop_capture_btn = ttk.Button(
            top_frame, text="停止定时捕获", command=self.stop_capture, 
            width=25, state=tk.DISABLED
        )
        self.stop_capture_btn.grid(row=0, column=1, padx=8, pady=5)
        
        # 第二排按钮（图片管理：刷新、识别、删除）
        self.refresh_list_btn = ttk.Button(
            top_frame, text="刷新图片列表", command=self.refresh_image_list, 
            width=25
        )
        self.refresh_list_btn.grid(row=1, column=0, padx=8, pady=5)
        
        self.recognize_selected_btn = ttk.Button(
            top_frame, text="识别选中图片", command=self.run_recognition, 
            width=25, state=tk.DISABLED
        )
        self.recognize_selected_btn.grid(row=1, column=1, padx=8, pady=5)
        
        self.delete_selected_btn = ttk.Button(
            top_frame, text="删除选中图片", command=self.delete_selected_image,
            width=25, state=tk.DISABLED, style="Delete.TButton"
        )
        self.delete_selected_btn.grid(row=1, column=2, padx=8, pady=5)
        
        # 2. 中间核心内容区域（拆分左右/上下，更清晰）
        middle_frame = ttk.Frame(self.root, padding="10")
        middle_frame.pack(fill=tk.BOTH, expand=True, anchor=tk.CENTER)
        
        # 2.1 左侧：图片列表（带自身滚动条，方便查看大量图片）
        left_frame = ttk.Frame(middle_frame, width=300)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=5)
        
        # 图片列表标签框
        list_label_frame = ttk.LabelFrame(left_frame, text=f"表情图片列表（{SAVE_FOLDER}）", padding="10")
        list_label_frame.pack(fill=tk.BOTH, expand=True)
        
        # Listbox + 垂直滚动条
        list_scroll = ttk.Scrollbar(list_label_frame, orient=tk.VERTICAL)
        self.image_listbox = tk.Listbox(
            list_label_frame, font=("SimHei", 10), selectmode=tk.SINGLE,
            yscrollcommand=list_scroll.set, height=20
        )
        list_scroll.config(command=self.image_listbox.yview)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.image_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.image_listbox.bind("<<ListboxSelect>>", self.on_image_select)
        
        # 2.2 右侧：图片预览+识别结果（上下布局）
        right_frame = ttk.Frame(middle_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # 右侧上：图片预览
        img_label_frame = ttk.LabelFrame(right_frame, text="选中图片预览", padding="15")
        img_label_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.img_label = ttk.Label(
            img_label_frame, text="未选中图片", relief=tk.SUNKEN,
            anchor=tk.CENTER, background="white"
        )
        self.img_label.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 右侧中：识别结果（网格布局，对齐更整齐）
        result_label_frame = ttk.LabelFrame(right_frame, text="识别结果", padding="15")
        result_label_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 结果标签（加粗突出关键信息）
        ttk.Label(result_label_frame, text="识别结果：", font=("SimHei", 12)).grid(
            row=0, column=0, padx=10, pady=8, sticky=tk.W
        )
        self.result_label = ttk.Label(
            result_label_frame, text="未识别", font=("SimHei", 12, "bold"), foreground="#2E86AB"
        )
        self.result_label.grid(row=0, column=1, padx=10, pady=8, sticky=tk.W)
        
        ttk.Label(result_label_frame, text="置信度：", font=("SimHei", 12)).grid(
            row=0, column=2, padx=20, pady=8, sticky=tk.W
        )
        self.confidence_label = ttk.Label(
            result_label_frame, text="--%", font=("SimHei", 12, "bold"), foreground="#A23B72"
        )
        self.confidence_label.grid(row=0, column=3, padx=10, pady=8, sticky=tk.W)
        
        # 右侧下：详细概率表格
        detail_label_frame = ttk.LabelFrame(right_frame, text="各表情置信度详情", padding="10")
        detail_label_frame.pack(fill=tk.BOTH, expand=True)
        
        self.detail_tree = ttk.Treeview(
            detail_label_frame, columns=("emotion", "confidence"), show="headings",
            height=8
        )
        self.detail_tree.heading("emotion", text="表情类别")
        self.detail_tree.heading("confidence", text="置信度(%)")
        self.detail_tree.column("emotion", width=150, anchor=tk.CENTER)
        self.detail_tree.column("confidence", width=150, anchor=tk.CENTER)
        
        # 表格滚动条
        tree_scroll = ttk.Scrollbar(
            detail_label_frame, orient=tk.VERTICAL, command=self.detail_tree.yview
        )
        self.detail_tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.detail_tree.pack(fill=tk.BOTH, expand=True)
        
        # 3. 底部状态栏（显示当前状态，工具感拉满）
        self.status_bar = ttk.Label(
            self.root, text="状态：就绪 - ONNX模型已加载（支持删除选中图片）", relief=tk.SUNKEN, anchor=tk.W,
            padding="5 3 5 3", font=("SimHei", 9)
        )
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
        
        # 初始化图片列表（按时间倒序，最新的在最上面）
        self.refresh_image_list()
    
    # 定时捕获逻辑
    def start_capture(self):
        """开启每1分钟定时捕获表情，捕获后自动识别"""
        self.start_capture_btn.config(state=tk.DISABLED)
        self.stop_capture_btn.config(state=tk.NORMAL)
        # 立即执行一次捕获+自动识别
        save_path = capture_emotion_to_png()
        auto_recognize_after_capture(self.model, save_path, self.root, self.status_bar)
        # 更新状态栏
        self.status_bar.config(text="状态：定时捕获已开启（每1分钟自动识别）")
        # 设置定时器
        self.capture_timer = self.root.after(CAPTURE_INTERVAL, self.capture_loop)
    
    def capture_loop(self):
        """捕获循环（持续定时执行，捕获后自动识别）"""
        save_path = capture_emotion_to_png()
        auto_recognize_after_capture(self.model, save_path, self.root, self.status_bar)
        # 重新设置定时器
        self.capture_timer = self.root.after(CAPTURE_INTERVAL, self.capture_loop)
    
    def stop_capture(self):
        """停止定时捕获表情"""
        if self.capture_timer:
            self.root.after_cancel(self.capture_timer)
            self.capture_timer = None
        # 恢复按钮状态+更新状态栏
        self.start_capture_btn.config(state=tk.NORMAL)
        self.stop_capture_btn.config(state=tk.DISABLED)
        self.refresh_image_list()
        self.status_bar.config(text="状态：定时捕获已停止")
    
    # 图片列表相关方法（优化为时间倒序排列）
    def refresh_image_list(self):
        """刷新表情文件夹中的图片列表（仅显示PNG文件，最新的在最上面）"""
        self.image_listbox.delete(0, tk.END)
        if not os.path.exists(SAVE_FOLDER):
            self.image_listbox.insert(0, "文件夹不存在")
            return
        try:
            # 筛选PNG文件并按时间倒序排列
            image_files = [f for f in os.listdir(SAVE_FOLDER) if f.lower().endswith(".png")]
            if not image_files:
                self.image_listbox.insert(0, "暂无PNG图片文件")
                return
            # 按文件名（时间戳）倒序，最新的在最上方
            image_files.sort(reverse=True)
            for img_file in image_files:
                self.image_listbox.insert(tk.END, img_file)
        except Exception as e:
            messagebox.showerror("列表刷新失败", f"错误信息：{str(e)}")
    
    def on_image_select(self, event):
        """选中列表中的图片，显示预览并启用识别/删除按钮"""
        selected_indices = self.image_listbox.curselection()
        if not selected_indices:
            return
        selected_filename = self.image_listbox.get(selected_indices[0])
        if selected_filename in ["文件夹不存在", "暂无PNG图片文件"]:
            self.selected_image_path = None
            self.recognize_selected_btn.config(state=tk.DISABLED)
            self.delete_selected_btn.config(state=tk.DISABLED)  
            return
        # 拼接完整文件路径+更新状态栏
        self.selected_image_path = os.path.join(SAVE_FOLDER, selected_filename)
        self.status_bar.config(text=f"状态：已选中图片 - {selected_filename}（可识别/删除）")
        # 显示图片预览
        try:
            img = Image.open(self.selected_image_path)
            img.thumbnail((500, 400), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.img_label.config(image=photo, text="")
            self.img_label.image = photo
            # 启用识别和删除按钮，清空之前的识别结果
            self.recognize_selected_btn.config(state=tk.NORMAL)
            self.delete_selected_btn.config(state=tk.NORMAL) 
            self.result_label.config(text="未识别")
            self.confidence_label.config(text="--%")
            # 清空详情表格
            for item in self.detail_tree.get_children():
                self.detail_tree.delete(item)
        except Exception as e:
            messagebox.showerror("图片预览失败", f"错误信息：{str(e)}")
            self.selected_image_path = None
            self.recognize_selected_btn.config(state=tk.DISABLED)
            self.delete_selected_btn.config(state=tk.DISABLED)  
    
    # 删除选中图片
    def delete_selected_image(self):
        """删除选中的图片，带确认弹窗，删除后自动刷新列表"""
        if not self.selected_image_path:
            messagebox.showerror("错误", "请先选中一张有效图片！")
            return
        #弹出确认弹窗，防止误删
        confirm = messagebox.askyesno("确认删除", f"是否确定删除图片：\n{os.path.basename(self.selected_image_path)}\n删除后无法恢复！")
        if not confirm:
            self.status_bar.config(text="状态：用户取消删除操作")
            return       
        try:
            #执行删除操作
            if os.path.exists(self.selected_image_path):
                os.remove(self.selected_image_path)
                print(f"🗑️  图片删除成功：{self.selected_image_path}")
                # 清理界面状态
                self.selected_image_path = None
                self.img_label.config(image="", text="图片已删除")
                self.result_label.config(text="未识别")
                self.confidence_label.config(text="--%")
                # 清空详情表格
                for item in self.detail_tree.get_children():
                    self.detail_tree.delete(item)
                # 禁用识别/删除按钮，刷新图片列表
                self.recognize_selected_btn.config(state=tk.DISABLED)
                self.delete_selected_btn.config(state=tk.DISABLED)
                self.refresh_image_list()
                # 更新状态栏
                self.status_bar.config(text="状态：选中图片已成功删除")
                messagebox.showinfo("删除成功", "图片已成功删除，列表已刷新！")
            else:
                messagebox.showwarning("删除失败", "图片文件不存在，可能已被删除！")
                self.refresh_image_list()
        except PermissionError:
            messagebox.showerror("删除失败", "图片正在被占用，无法删除！请关闭相关程序后重试。")
        except Exception as e:
            messagebox.showerror("删除失败", f"错误信息：{str(e)}")

    # 识别逻辑
    def run_recognition(self):
        """执行选中图片的表情识别，负面情绪播放提示音，显示结果"""
        if not self.model:
            messagebox.showerror("错误", "ONNX模型未加载，无法识别！")
            return
        if not self.selected_image_path:
            messagebox.showerror("错误", "请先选中一张图片！")
            return
        # 执行识别
        pred_emotion, pred_confidence, pred_probs = recognize_emotion(
            self.model, self.selected_image_path
        )
        if pred_emotion is None:
            self.status_bar.config(text="状态：选中图片识别失败")
            return
        # 更新识别结果标签+状态栏
        self.result_label.config(text=f"{pred_emotion}")
        self.confidence_label.config(text=f"{pred_confidence}%")
        self.status_bar.config(text=f"状态：已识别选中图片 - {pred_emotion}（置信度：{pred_confidence}%）")
        # 负面情绪播放提示音
        if pred_emotion in NEGATIVE_EMOTIONS:
            play_negative_alert()
            print(f"⚠️  选中图片识别到负面情绪：{pred_emotion}，已播放提醒音")
        
        # 更新详情表格
        for item in self.detail_tree.get_children():
            self.detail_tree.delete(item)
        for idx, emotion in EMOTION_MAP.items():
            confidence = round(pred_probs[idx] * 100, 2)
            self.detail_tree.insert("", tk.END, values=(emotion, confidence))

# ===================== 程序入口 =====================
if __name__ == "__main__":
    # 检查模型文件是否存在（开发环境）
    model_path = get_resource_path(MODEL_NAME)
    if not os.path.exists(model_path):
        messagebox.showwarning("警告", f"未找到ONNX模型文件：{model_path}\n请确保文件与程序同目录！")
    
    # 创建主窗口并运行（解决tkinter中文乱码）
    root = tk.Tk()
    root.option_add("*Font", "SimHei 9")
    app = EmotionRecognitionGUI(root)
    root.mainloop()