import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import json
from datetime import datetime

class PredictionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("你猜")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f0f0')
        
        # 初始化数据存储
        self.data_file = "prediction_data.json"
        self.model_file = "trained_model.pkl"
        self.label_encoders = {}
        
        # 加载现有数据
        self.database = self.load_data()
        
        # 创建GUI组件
        self.create_widgets()
        
        # 初始训练模型
        self.train_model()
    
    def load_data(self):
        """从文件加载数据库"""
        if os.path.exists(self.data_file):
            try:
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {"acc": [], "ot": []}
        return {"acc": [], "ot": []}
    
    def save_data(self):
        """保存数据库到文件"""
        with open(self.data_file, 'w', encoding='utf-8') as f:
            json.dump(self.database, f, ensure_ascii=False, indent=2)
    
    def create_widgets(self):
        """创建所有GUI组件"""
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # 标题
        title_label = ttk.Label(
            main_frame, 
            text="你猜", 
            font=("Arial", 16, "bold"),
            foreground="#2c3e50"
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 数据库管理部分
        db_frame = ttk.LabelFrame(main_frame, text="库管理", padding="10")
        db_frame.grid(row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 条件输入
        ttk.Label(db_frame, text="条件:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.acc_entry = ttk.Entry(db_frame, width=30)
        self.acc_entry.grid(row=0, column=1, padx=5, pady=5, sticky=(tk.W, tk.E))
        
        # 结果输入
        ttk.Label(db_frame, text="结果:").grid(row=0, column=2, padx=5, pady=5, sticky=tk.W)
        self.ot_entry = ttk.Entry(db_frame, width=30)
        self.ot_entry.grid(row=0, column=3, padx=5, pady=5, sticky=(tk.W, tk.E))
        
        # 添加记录按钮
        add_btn = ttk.Button(db_frame, text="添加到库", command=self.add_to_database)
        add_btn.grid(row=0, column=4, padx=5, pady=5)
        
        # 数据库显示区域
        db_display_frame = ttk.LabelFrame(main_frame, text="库内容", padding="10")
        db_display_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))
        
        # 创建Treeview显示数据库
        columns = ("ID", "条件", "结果")
        self.tree = ttk.Treeview(db_display_frame, columns=columns, show="headings", height=8)
        
        for col in columns:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=150)
        
        self.tree.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 添加滚动条
        scrollbar = ttk.Scrollbar(db_display_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        
        # 按钮框架
        btn_frame = ttk.Frame(db_display_frame)
        btn_frame.grid(row=1, column=0, columnspan=2, pady=(10, 0))
        
        ttk.Button(btn_frame, text="刷新数据库", command=self.refresh_database).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="删除选中", command=self.delete_selected).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="清除数据库", command=self.clear_database).pack(side=tk.LEFT, padx=5)
        
        # 预测部分
        predict_frame = ttk.LabelFrame(main_frame, text="预测功能", padding="10")
        predict_frame.grid(row=3, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # 已知条件输入
        ttk.Label(predict_frame, text="已知条件:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.iacc_entry = ttk.Entry(predict_frame, width=40)
        self.iacc_entry.grid(row=0, column=1, padx=5, pady=5, sticky=(tk.W, tk.E))
        
        # 预测按钮
        predict_btn = ttk.Button(predict_frame, text="预测结果", command=self.predict_result)
        predict_btn.grid(row=0, column=2, padx=5, pady=5)
        
        # 预测结果显示
        ttk.Label(predict_frame, text="预估结果:").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.oot_var = tk.StringVar()
        oot_display = ttk.Entry(predict_frame, textvariable=self.oot_var, width=40, state="readonly")
        oot_display.grid(row=1, column=1, padx=5, pady=5, sticky=(tk.W, tk.E))
        
        # 模型管理部分
        model_frame = ttk.LabelFrame(main_frame, text="模型管理", padding="10")
        model_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(0, 10))
        
        ttk.Button(model_frame, text="重新训练模型", command=self.train_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(model_frame, text="保存模型", command=self.save_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(model_frame, text="加载模型", command=self.load_model).pack(side=tk.LEFT, padx=5)
        
        # 状态栏
        self.status_var = tk.StringVar(value="就绪")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.grid(row=5, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # 日志区域
        log_frame = ttk.LabelFrame(main_frame, text="系统日志", padding="10")
        log_frame.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8, width=100)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # 配置权重
        db_display_frame.rowconfigure(0, weight=1)
        db_display_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        
        # 初始刷新数据库显示
        self.refresh_database()
    
    def log_message(self, message):
        """添加日志消息"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.log_text.see(tk.END)
        self.status_var.set(message)
    
    def add_to_database(self):
        """添加新数据到库"""
        acc = self.acc_entry.get().strip()
        ot = self.ot_entry.get().strip()
        
        if not acc or not ot:
            messagebox.showwarning("输入错误", "条件和结果都不能为空！")
            return
        
        # 添加到数据库
        self.database["acc"].append(acc)
        self.database["ot"].append(ot)
        
        # 保存到文件
        self.save_data()
        
        # 清空输入框
        self.acc_entry.delete(0, tk.END)
        self.ot_entry.delete(0, tk.END)
        
        # 刷新显示
        self.refresh_database()
        
        # 重新训练模型
        self.train_model()
        
        self.log_message(f"已添加记录: 条件='{acc}', 结果='{ot}'")
    
    def refresh_database(self):
        """刷新数据库显示"""
        # 清除现有显示
        for item in self.tree.get_children():
            self.tree.delete(item)
        
        # 添加数据
        for i, (acc, ot) in enumerate(zip(self.database["acc"], self.database["ot"]), 1):
            self.tree.insert("", tk.END, values=(i, acc, ot))
        
        self.log_message(f"库已刷新，共有 {len(self.database['acc'])} 条记录")
    
    def delete_selected(self):
        """删除选中的记录"""
        selected_items = self.tree.selection()
        if not selected_items:
            messagebox.showwarning("选择错误", "请先选择要删除的记录！")
            return
        
        # 获取选中的索引
        indices = []
        for item in selected_items:
            values = self.tree.item(item, "values")
            indices.append(int(values[0]) - 1)  # 转换为0-based索引
        
        # 从大到小排序，避免删除时索引变化
        indices.sort(reverse=True)
        
        # 删除数据
        for idx in indices:
            del self.database["acc"][idx]
            del self.database["ot"][idx]
        
        # 保存和刷新
        self.save_data()
        self.refresh_database()
        self.train_model()
        
        self.log_message(f"已删除 {len(selected_items)} 条记录")
    
    def clear_database(self):
        """清除整个数据库"""
        if messagebox.askyesno("确认", "确定要清除整个库吗？"):
            self.database = {"acc": [], "ot": []}
            self.save_data()
            self.refresh_database()
            self.log_message("数据库已清空")
    
    def train_model(self):
        """训练机器学习模型"""
        if len(self.database["acc"]) < 5:
            self.log_message("数据量不足，无法训练模型（至少需要5条记录）")
            return
        
        try:
            # 准备数据
            df = pd.DataFrame({
                'acc': self.database["acc"],
                'ot': self.database["ot"]
            })
            
            # 编码分类数据
            self.label_encoders = {}
            for column in ['acc', 'ot']:
                le = LabelEncoder()
                df[column] = le.fit_transform(df[column])
                self.label_encoders[column] = le
            
            # 分割特征和标签
            X = df[['acc']]
            y = df['ot']
            
            # 训练模型
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            self.model.fit(X, y)
            
            # 评估模型
            train_score = self.model.score(X, y)
            
            self.log_message(f"模型训练完成，训练集准确率: {train_score:.2%}")
            
            # 保存标签编码器
            with open('label_encoders.pkl', 'wb') as f:
                pickle.dump(self.label_encoders, f)
                
        except Exception as e:
            self.log_message(f"模型训练失败: {str(e)}")
    
    def predict_result(self):
        """根据输入条件预测结果"""
        if not hasattr(self, 'model'):
            messagebox.showwarning("模型错误", "请先添加数据并训练模型！")
            return
        
        iacc = self.iacc_entry.get().strip()
        if not iacc:
            messagebox.showwarning("输入错误", "请输入已知条件！")
            return
        
        try:
            # 检查条件是否在编码器中
            if 'acc' in self.label_encoders:
                # 尝试转换输入
                try:
                    iacc_encoded = self.label_encoders['acc'].transform([iacc])[0]
                except ValueError:
                    # 如果条件不在训练数据中，使用最近似的处理
                    # 这里简单地将未知值映射为-1
                    iacc_encoded = -1
                
                # 预测
                prediction_encoded = self.model.predict([[iacc_encoded]])[0]
                
                # 解码预测结果
                oot = self.label_encoders['ot'].inverse_transform([prediction_encoded])[0]
                
                self.oot_var.set(oot)
                self.log_message(f"预测完成: 条件='{iacc}' -> 结果='{oot}'")
            else:
                messagebox.showwarning("模型错误", "模型尚未训练，请先添加数据并训练模型！")
                
        except Exception as e:
            self.log_message(f"预测失败: {str(e)}")
            messagebox.showerror("预测错误", f"预测过程中发生错误: {str(e)}")
    
    def save_model(self):
        """保存训练好的模型"""
        if hasattr(self, 'model'):
            try:
                with open(self.model_file, 'wb') as f:
                    pickle.dump(self.model, f)
                self.log_message(f"模型已保存到 {self.model_file}")
            except Exception as e:
                self.log_message(f"保存模型失败: {str(e)}")
        else:
            messagebox.showwarning("保存错误", "没有可保存的模型，请先训练模型！")
    
    def load_model(self):
        """加载已保存的模型"""
        if os.path.exists(self.model_file) and os.path.exists('label_encoders.pkl'):
            try:
                with open(self.model_file, 'rb') as f:
                    self.model = pickle.load(f)
                
                with open('label_encoders.pkl', 'rb') as f:
                    self.label_encoders = pickle.load(f)
                
                self.log_message(f"模型已从 {self.model_file} 加载")
            except Exception as e:
                self.log_message(f"加载模型失败: {str(e)}")
        else:
            messagebox.showwarning("加载错误", "模型文件不存在，请先训练并保存模型！")

def main():
    root = tk.Tk()
    app = PredictionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
