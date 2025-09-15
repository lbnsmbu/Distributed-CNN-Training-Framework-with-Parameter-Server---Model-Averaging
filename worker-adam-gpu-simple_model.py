import socket
import json
import numpy as np
import time
import threading
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import random
import traceback
import os
import matplotlib.pyplot as plt
import pandas as pd

class WorkerNode:
    def __init__(self, worker_id, host='localhost', port=12345, learning_rate=0.01, gpu_id=None, optimizer='adam'):
        # 初始化基本属性
        self.worker_id = worker_id
        self.host = host
        self.port = port
        self.learning_rate = learning_rate
        self.gpu_id = gpu_id
        self.optimizer_type = optimizer.lower()  # 优化器类型（sgd或adam）
        
        # 设置设备（GPU或CPU）
        self.device = self._get_device()
        print(f"[{self.worker_id}] Using device: {self.device}")
        print(f"[{self.worker_id}] Using optimizer: {self.optimizer_type.upper()}")
        
        # 初始化模型并移动到设备
        self.model = SimpleCNNModel().to(self.device)
        self.current_epoch = 0
        self.running = True
        self.buffer = b''  # 消息缓冲区
        
        # 训练历史记录
        self.train_history = {
            'epoch': [],
            'initial_loss': [],
            'final_loss': [],
            'val_accuracy': []
        }
        
        # 准备本地数据
        self._prepare_local_data()
    
    def _get_device(self):
        """根据配置确定使用GPU还是CPU"""
        if self.gpu_id is not None and torch.cuda.is_available():
            # 如果指定了GPU ID且可用
            device = torch.device(f"cuda:{self.gpu_id}")
            torch.cuda.set_device(device)  # 设置当前设备
            return device
        elif torch.cuda.is_available():
            # 如果没有指定但GPU可用，使用默认GPU
            return torch.device("cuda")
        else:
            # 没有GPU可用，使用CPU
            return torch.device("cpu")
    
    def _prepare_local_data(self):
        """准备FashionMNIST数据集"""
        # 确保数据目录存在
        os.makedirs('./data', exist_ok=True)
        
        # 数据预处理
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),  # 数据增强
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        # 下载训练数据集
        train_dataset = datasets.FashionMNIST('./data', train=True, download=True, transform=transform)
        
        # 分割数据集 (每个工作节点获得不同的子集)
        total_size = len(train_dataset)
        try:
            # 尝试从worker_id中提取数字部分
            worker_seed = int(self.worker_id.split('_')[-1]) 
        except:
            # 如果worker_id不包含数字，使用随机种子
            worker_seed = random.randint(1, 10000)
        
        torch.manual_seed(worker_seed)
        random.seed(worker_seed)
        
        # 将数据集分成训练集和验证集
        train_size = int(0.8 * total_size)
        val_size = total_size - train_size
        train_subset, val_subset = random_split(train_dataset, [train_size, val_size])
        
        # 从训练集中取一部分作为本地数据
        local_size = int(0.4 * len(train_subset))  # 使用40%的数据
        
        _, self.local_dataset = random_split(
            train_subset, 
            [len(train_subset) - local_size, local_size]
        )
        
        # 创建数据加载器
        self.data_loader = DataLoader(
            self.local_dataset, 
            batch_size=32,
            shuffle=True
        )
        
        # 验证集
        self.val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)
        
        print(f"[{self.worker_id}] Loaded {len(self.local_dataset)} training samples")
    
    def connect_to_server(self):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((self.host, self.port))
            print(f"[{self.worker_id}] Connected to server at {self.host}:{self.port}")
            self.register()
            receive_thread = threading.Thread(target=self.receive_messages, daemon=True)
            receive_thread.start()
            
        except ConnectionRefusedError:
            print(f"[{self.worker_id}] Connection refused. Is the server running?")
        except Exception as e:
            print(f"[{self.worker_id}] Connection error: {str(e)}")
            traceback.print_exc()
    
    def register(self):
        message = json.dumps({
            'type': 'register',
            'worker_id': self.worker_id,
            'optimizer': self.optimizer_type  # 告诉服务器使用的优化器类型
        }) + '<END>'
        try:
            self.socket.sendall(message.encode('utf-8'))
            print(f"[{self.worker_id}] Sent registration")
        except Exception as e:
            print(f"[{self.worker_id}] Registration failed: {str(e)}")
            traceback.print_exc()
    
    def receive_messages(self):
        """接收服务器消息（处理大消息和分块接收）"""
        try:
            while self.running:
                # 从缓冲区中查找完整消息
                while b'<END>' in self.buffer:
                    # 提取一条完整消息
                    end_index = self.buffer.index(b'<END>')
                    message_data = self.buffer[:end_index]
                    self.buffer = self.buffer[end_index+5:]  # 移除已处理消息
                    
                    try:
                        message = json.loads(message_data.decode('utf-8'))
                        self.process_message(message)
                    except json.JSONDecodeError:
                        print(f"[{self.worker_id}] Invalid JSON from server: {message_data[:100]}...")
                
                # 接收新数据
                chunk = self.socket.recv(4096)
                if not chunk:
                    print(f"[{self.worker_id}] Server disconnected")
                    break
                
                self.buffer += chunk
                
                # 如果缓冲区过大，可能是错误状态
                if len(self.buffer) > 10 * 1024 * 1024:  # 10MB
                    print(f"[{self.worker_id}] Buffer too large, resetting connection")
                    break
        
        except ConnectionResetError:
            print(f"[{self.worker_id}] Connection reset by server")
        except Exception as e:
            print(f"[{self.worker_id}] Receive error: {str(e)}")
            traceback.print_exc()
        finally:
            self.socket.close()
            print(f"[{self.worker_id}] Disconnected from server")
    
    def process_message(self, message):
        """处理接收到的完整消息"""
        if message['type'] == 'model_update':
            print(f"[{self.worker_id}] Received global model for epoch {message['epoch']}")
            self.current_epoch = message['epoch']
            
            # 从服务器加载全局模型参数
            with torch.no_grad():
                for param, weights in zip(self.model.parameters(), message['model']):
                    # 将参数转换为张量并移动到设备
                    tensor_weights = torch.tensor(weights).to(self.device)
                    param.copy_(tensor_weights)
            
            # 开始本地训练
            self.local_train()
        
        elif message['type'] == 'stop':
            print(f"[{self.worker_id}] Received stop signal")
            self.running = False
            # 训练结束后绘制收敛曲线
            self.plot_convergence()
    
    def local_train(self):
        """执行本地训练并更新模型参数"""
        print(f"[{self.worker_id}] Starting local training for epoch {self.current_epoch}")
        
        try:
            # 设置模型为训练模式
            self.model.train()
            criterion = nn.CrossEntropyLoss()
            
            # 根据优化器类型选择优化器
            if self.optimizer_type == 'sgd':
                optimizer = optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9)
            else:  # 默认为Adam
                optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
            
            # 记录初始损失
            initial_loss = 0
            samples = 0
            self.model.eval()
            with torch.no_grad():
                for images, labels in self.data_loader:
                    # 将数据移动到设备
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    initial_loss += loss.item() * images.size(0)
                    samples += images.size(0)
            initial_loss /= samples if samples > 0 else 1
            
            # 执行一个epoch的训练
            self.model.train()
            for images, labels in self.data_loader:
                # 将数据移动到设备
                images, labels = images.to(self.device), labels.to(self.device)
                
                # 清零梯度
                optimizer.zero_grad()
                
                # 前向传播
                outputs = self.model(images)
                
                # 计算损失
                loss = criterion(outputs, labels)
                
                # 反向传播
                loss.backward()
                
                # 更新参数
                optimizer.step()
            
            # 记录最终损失
            final_loss = 0
            self.model.eval()
            with torch.no_grad():
                for images, labels in self.data_loader:
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    final_loss += loss.item() * images.size(0)
            final_loss /= samples if samples > 0 else 1
            
            print(f"[{self.worker_id}] Loss: {initial_loss:.4f} -> {final_loss:.4f} "
                f"({'improved' if final_loss < initial_loss else 'worsened'})")
            
            # 评估本地模型
            val_accuracy = self.evaluate_local_model()
            print(f"[{self.worker_id}] Local validation accuracy: {val_accuracy:.2f}%")
            
            # 记录训练历史
            self.train_history['epoch'].append(self.current_epoch)
            self.train_history['initial_loss'].append(initial_loss)
            self.train_history['final_loss'].append(final_loss)
            self.train_history['val_accuracy'].append(val_accuracy)
            model_params = [param.data.cpu().numpy().tolist() for param in self.model.parameters()]
            
            # 打印模型参数统计信息
            for i, param in enumerate(model_params):
                param_array = np.array(param)
                print(f"[{self.worker_id}] Layer {i} parameter - min: {np.min(param_array):.6f}, "
                    f"max: {np.max(param_array):.6f}, mean: {np.mean(param_array):.6f}")
            
            # 发送模型参数更新到服务器
            self.send_model_update(model_params)
        
        except Exception as e:
            print(f"[{self.worker_id}] Error during local training: {str(e)}")
            traceback.print_exc()
            # 发生错误时发送当前模型参数
            model_params = [param.data.cpu().numpy().tolist() for param in self.model.parameters()]
            self.send_model_update(model_params)
    
    def evaluate_local_model(self):
        """评估本地模型在验证集上的性能"""
        try:
            self.model.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in self.val_loader:
                    # 将数据移动到设备
                    images, labels = images.to(self.device), labels.to(self.device)
                    outputs = self.model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            accuracy = 100 * correct / total if total > 0 else 0
            return accuracy
        except Exception as e:
            print(f"[{self.worker_id}] Error during evaluation: {str(e)}")
            return 0
    
    def send_model_update(self, model_params):
        """发送更新后的模型参数到服务器"""
        message = json.dumps({
            'type': 'model_update',
            'worker_id': self.worker_id,
            'model_params': model_params,  # 发送模型参数而不是梯度
            'epoch': self.current_epoch
        }) + '<END>'
        
        try:
            self.socket.sendall(message.encode('utf-8'))
            print(f"[{self.worker_id}] Sent model update for epoch {self.current_epoch}")
        except (ConnectionResetError, BrokenPipeError):
            print(f"[{self.worker_id}] Connection lost while sending update")
        except Exception as e:
            print(f"[{self.worker_id}] Send update failed: {str(e)}")
            traceback.print_exc()
    
    def plot_convergence(self):
        """绘制收敛曲线"""
        if not self.train_history['epoch']:
            print(f"[{self.worker_id}] No training history to plot")
            return
        
        # 创建收敛曲线图
        plt.figure(figsize=(12, 8))
        
        # 损失曲线
        plt.subplot(2, 1, 1)
        plt.plot(self.train_history['epoch'], self.train_history['initial_loss'], 'b-', label='Initial Loss')
        plt.plot(self.train_history['epoch'], self.train_history['final_loss'], 'r-', label='Final Loss')
        plt.title(f'Worker {self.worker_id} Loss Convergence')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # 准确率曲线
        plt.subplot(2, 1, 2)
        plt.plot(self.train_history['epoch'], self.train_history['val_accuracy'], 'g-')
        plt.title(f'Worker {self.worker_id} Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(f'worker_{self.worker_id}_convergence.png')
        print(f"[{self.worker_id}] Saved convergence curve to worker_{self.worker_id}_convergence.png")

# CNN模型
class SimpleCNNModel(nn.Module):
    def __init__(self):
        super(SimpleCNNModel, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(0.25)  # 添加Dropout防止过拟合
    
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(-1, 64 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Worker Node for Distributed Training')
    parser.add_argument('--id', type=str, required=True, help='Worker ID')
    parser.add_argument('--host', type=str, default='localhost', help='Server host address')
    parser.add_argument('--port', type=int, default=12345, help='Server port')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--gpu', type=int, default=None, help='GPU ID to use (if available)')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['sgd', 'adam'], 
                        help='Optimizer type: sgd or adam')
    
    args = parser.parse_args()
    
    worker = WorkerNode(
        worker_id=args.id,
        host=args.host,
        port=args.port,
        learning_rate=args.lr,
        gpu_id=args.gpu,
        optimizer=args.optimizer
    )
    worker.connect_to_server()
    
    try:
        while worker.running:
            time.sleep(1)
    except KeyboardInterrupt:
        worker.running = False
        print(f"[{args.id}] Exiting...")