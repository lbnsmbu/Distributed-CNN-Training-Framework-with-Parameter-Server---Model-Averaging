import socket
import threading
import json
import numpy as np
import time
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import traceback
import os
from collections import defaultdict
import msgpack  # 添加MessagePack支持

class ParameterServer:
    def __init__(self, host='0.0.0.0', port=12345, num_workers=2, use_gpu=False):
        self.host = host
        self.port = port
        self.num_workers = num_workers
        self.workers = {}
        self.lock = threading.Lock()
        self.condition = threading.Condition()
        self.epoch = 0
        self.max_epochs = 20
        self.use_gpu = use_gpu
        self.buffer_size = 65536  # 增加缓冲区大小以处理更大的模型
        
        # 设置设备（GPU或CPU）
        self.device = torch.device("cuda:0" if torch.cuda.is_available() and use_gpu else "cpu")
        print(f"[SERVER] Using device: {self.device}")
        
        # 初始化全局模型 - 使用更复杂的模型
        self.global_model = ComplexCNNModel().to(self.device)
        self.global_params = [param.data.cpu().numpy().tolist() for param in self.global_model.parameters()]
        
        self.model_updates = defaultdict(lambda: None)
        self.received_updates = 0
        self.best_accuracy = 0.0
        self.epoch_times = []  # 记录每轮训练时间
        self.worker_optimizers = {}  # 记录每个worker使用的优化器类型

    def start(self):
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(5)
            print(f"[SERVER] Listening on {self.host}:{self.port} for {self.num_workers} workers...")
            
            accept_thread = threading.Thread(target=self.accept_connections, daemon=True)
            accept_thread.start()
            
            print("[SERVER] Waiting for workers to connect...")
            with self.condition:
                while len(self.workers) < self.num_workers:
                    self.condition.wait()
            
            print(f"[SERVER] All {self.num_workers} workers connected. Starting training...")
            self.train()
            
        except Exception as e:
            print(f"[SERVER] Error: {str(e)}")
            traceback.print_exc()
        finally:
            self.server_socket.close()
            print("[SERVER] Server shutdown.")
    
    def accept_connections(self):
        try:
            while len(self.workers) < self.num_workers:
                client_socket, addr = self.server_socket.accept()
                worker_id = f"worker_{len(self.workers) + 1}"
                print(f"[SERVER] Accepted connection from {addr} as {worker_id}")
                
                with self.lock:
                    self.workers[worker_id] = {
                        'socket': client_socket,
                        'address': addr,
                        'thread': threading.Thread(target=self.handle_worker, args=(worker_id, client_socket))
                    }
                    self.workers[worker_id]['thread'].daemon = True
                    self.workers[worker_id]['thread'].start()
                
                with self.condition:
                    if len(self.workers) == self.num_workers:
                        self.condition.notify_all()
        
        except Exception as e:
            print(f"[SERVER] Accept connections error: {str(e)}")
            traceback.print_exc()
    
    def handle_worker(self, worker_id, client_socket):
        try:
            buffer = b''
            while self.epoch < self.max_epochs:
                # 增加接收缓冲区大小以处理更大的模型
                chunk = client_socket.recv(self.buffer_size)
                if not chunk:
                    break
                buffer += chunk
                
                while b'<END>' in buffer:
                    end_index = buffer.index(b'<END>')
                    data = buffer[:end_index]
                    buffer = buffer[end_index+5:]
                    
                    try:
                        # 使用MessagePack反序列化
                        message = msgpack.unpackb(data, raw=False)
                    except:
                        print(f"[SERVER] Invalid message from {worker_id}")
                        continue
                    
                    if message['type'] == 'register':
                        print(f"[SERVER] Registered {worker_id}")
                        # 记录worker使用的优化器类型
                        optimizer_type = message.get('optimizer', 'adam')
                        self.worker_optimizers[worker_id] = optimizer_type
                        print(f"[SERVER] Worker {worker_id} using {optimizer_type.upper()} optimizer")
                        self.send_model(client_socket, self.global_params)
                    
                    elif message['type'] == 'model_update':
                        if 'model_params' not in message or not message['model_params']:
                            print(f"[SERVER] Invalid model update from {worker_id}: missing model parameters")
                            continue
                        
                        if len(message['model_params']) != len(self.global_params):
                            print(f"[SERVER] Model parameter length mismatch from {worker_id}: "
                                  f"expected {len(self.global_params)}, got {len(message['model_params'])}")
                            continue
                        
                        print(f"[SERVER] Received model update from {worker_id} for epoch {message['epoch']}")
                        
                        if message['epoch'] == self.epoch:
                            with self.lock:
                                model_params = []
                                for param in message['model_params']:
                                    try:
                                        model_params.append(np.array(param, dtype=np.float32).tolist())
                                    except:
                                        print(f"[SERVER] Failed to convert model parameter from {worker_id}")
                                        model_params = None
                                        break
                                
                                if model_params is not None:
                                    self.model_updates[worker_id] = model_params
                                    self.received_updates += 1
                            
                            if self.received_updates == self.num_workers:
                                with self.condition:
                                    self.condition.notify_all()
        
        except ConnectionResetError:
            print(f"[SERVER] Connection with {worker_id} reset")
        except Exception as e:
            print(f"[SERVER] Error handling worker {worker_id}: {str(e)}")
            traceback.print_exc()
        finally:
            client_socket.close()
            with self.lock:
                if worker_id in self.workers:
                    del self.workers[worker_id]
                    print(f"[SERVER] Worker {worker_id} disconnected")
    
    def train(self):
        try:
            for epoch in range(self.max_epochs):
                start_time = time.time()
                self.epoch = epoch
                print(f"\n[SERVER] Starting epoch {epoch + 1}/{self.max_epochs}")
                
                # 更新模型参数并准备广播
                with torch.no_grad():
                    for param, new_value in zip(self.global_model.parameters(), self.global_params):
                        # 将参数移动到正确的设备
                        tensor_value = torch.tensor(new_value).to(self.device)
                        param.copy_(tensor_value)
                
                with self.lock:
                    self.model_updates.clear()
                    self.received_updates = 0
                
                self.broadcast_model(self.global_params)
                
                with self.condition:
                    while self.received_updates < self.num_workers:
                        print(f"[SERVER] Waiting for updates ({self.received_updates}/{self.num_workers})...")
                        self.condition.wait(timeout=180)  # 增加超时时间以适应复杂模型
                        if self.received_updates < self.num_workers and time.time() - start_time > 180:
                            print(f"[SERVER] Timeout waiting for updates. Proceeding with {self.received_updates}/{self.num_workers} updates.")
                            break
                
                if self.received_updates > 0:
                    # 计算模型平均
                    avg_model_params = []
                    for i in range(len(self.global_params)):
                        layer_params = []
                        for worker_id in self.model_updates:
                            if self.model_updates[worker_id] is not None:
                                layer_params.append(np.array(self.model_updates[worker_id][i]))
                        
                        if layer_params:
                            # 计算该层参数的平均值
                            avg_layer = np.mean(layer_params, axis=0)
                            avg_model_params.append(avg_layer.tolist())
                    
                    # 打印模型参数统计信息
                    print(f"[SERVER] Model parameter stats after aggregation:")
                    for i, param in enumerate(avg_model_params):
                        param_array = np.array(param)
                        print(f"  Layer {i}: min={np.min(param_array):.6f}, "
                              f"max={np.max(param_array):.6f}, mean={np.mean(param_array):.6f}")
                    
                    # 更新全局模型参数
                    self.global_params = avg_model_params
                    
                    # 评估全局模型
                    accuracy = self.evaluate_model()
                    
                    # 保存最佳模型
                    if accuracy > self.best_accuracy:
                        self.best_accuracy = accuracy
                        torch.save(self.global_model.state_dict(), 'best_model.pth')
                        print(f"[SERVER] New best model saved with accuracy: {accuracy:.2f}%")
                    
                    epoch_time = time.time() - start_time
                    self.epoch_times.append(epoch_time)
                    print(f"[SERVER] Epoch {epoch + 1} completed. Accuracy: {accuracy:.2f}% | Time: {epoch_time:.2f}s")
                else:
                    print(f"[SERVER] No updates received in epoch {epoch + 1}. Stopping training.")
                    break
            
            print("\n[SERVER] Training completed!")
            avg_epoch_time = sum(self.epoch_times) / len(self.epoch_times)
            print(f"[SERVER] Best accuracy achieved: {self.best_accuracy:.2f}%")
            print(f"[SERVER] Average epoch time: {avg_epoch_time:.2f}s")
            print(f"[SERVER] Total training time: {sum(self.epoch_times):.2f}s")
            
            # 打印每个worker使用的优化器类型
            print("\n[SERVER] Worker optimizer summary:")
            for worker_id, optimizer in self.worker_optimizers.items():
                print(f"  {worker_id}: {optimizer.upper()}")
            
            self.broadcast_stop()
        
        except Exception as e:
            print(f"[SERVER] Training error: {str(e)}")
            traceback.print_exc()
    
    def evaluate_model(self):
        """评估全局模型性能"""
        # 数据预处理
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        # 加载FashionMNIST测试数据集
        test_dataset = datasets.FashionMNIST('./data', train=False, download=True, transform=transform)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)
        
        # 确保模型在正确的设备上评估
        self.global_model.to(self.device)
        
        # 加载当前全局模型参数
        with torch.no_grad():
            for param, weights in zip(self.global_model.parameters(), self.global_params):
                tensor_weights = torch.tensor(weights).to(self.device)
                param.copy_(tensor_weights)
        
        self.global_model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        return accuracy
    
    def broadcast_model(self, model):
        """广播模型更新到所有工作节点（使用MessagePack）"""
        message = {
            'type': 'model_update',
            'model': model,
            'epoch': self.epoch
        }
        packed = msgpack.packb(message) + b'<END>'
        
        with self.lock:
            for worker_id, info in self.workers.items():
                try:
                    info['socket'].sendall(packed)
                    print(f"[SERVER] Sent model to {worker_id}")
                except (ConnectionResetError, BrokenPipeError):
                    print(f"[SERVER] Failed to send model to {worker_id}")
                except Exception as e:
                    print(f"[SERVER] Error sending to {worker_id}: {str(e)}")
    
    def send_model(self, socket, model):
        """发送模型更新到单个工作节点（使用MessagePack）"""
        message = {
            'type': 'model_update',
            'model': model,
            'epoch': self.epoch
        }
        packed = msgpack.packb(message) + b'<END>'
        try:
            socket.sendall(packed)
        except Exception as e:
            print(f"[SERVER] Error sending initial model: {str(e)}")
    
    def broadcast_stop(self):
        """广播停止信号到所有工作节点（使用MessagePack）"""
        message = {'type': 'stop'}
        packed = msgpack.packb(message) + b'<END>'
        
        with self.lock:
            for worker_id, info in self.workers.items():
                try:
                    info['socket'].sendall(packed)
                    print(f"[SERVER] Sent stop signal to {worker_id}")
                except:
                    pass  # 忽略发送失败

# 更复杂的CNN模型
class ComplexCNNModel(nn.Module):
    def __init__(self):
        super(ComplexCNNModel, self).__init__()
        # 增加卷积层数量和通道数
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)  # 添加批归一化
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        
        # 增加全连接层大小
        self.fc1 = nn.Linear(256 * 3 * 3, 512) 
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 10)
        
        # 增加Dropout比例
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        # 输入尺寸: [batch, 1, 28, 28]
        x = F.relu(self.bn1(self.conv1(x)))  # [batch, 64, 28, 28]
        x = self.pool(x)  # [batch, 64, 14, 14]
        
        x = F.relu(self.bn2(self.conv2(x)))  # [batch, 128, 14, 14]
        x = self.pool(x)  # [batch, 128, 7, 7]
        
        x = F.relu(self.bn3(self.conv3(x)))  # [batch, 256, 7, 7]
        x = self.pool(x)  # [batch, 256, 3, 3]
        
        x = x.view(-1, 256 * 3 * 3)  # 展平
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.dropout(x)
        x = self.fc4(x)
        return x

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Parameter Server for Distributed Training')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host address')
    parser.add_argument('--port', type=int, default=12345, help='Server port')
    parser.add_argument('--workers', type=int, required=True, help='Number of workers')
    parser.add_argument('--epochs', type=int, default=20, help='Maximum training epochs')
    parser.add_argument('--gpu', action='store_true', help='Use GPU if available')
    
    args = parser.parse_args()
    
    server = ParameterServer(
        host=args.host,
        port=args.port,
        num_workers=args.workers,
        use_gpu=args.gpu
    )
    server.max_epochs = args.epochs
    
    try:
        server.start()
    except KeyboardInterrupt:
        print("\n[SERVER] Server stopped by user")