import matplotlib.pyplot as plt
import pandas as pd
import sys

def main():
    try:
        data = pd.read_csv('/tmp/loss_data.csv', names=['step', 'loss'])
        
        # Training loop resets step at each epoch, so we need to create a global step
        global_steps = []
        current_global = 0
        last_step = -1
        
        for step in data['step']:
            if step < last_step:
                current_global += 1
            global_steps.append(current_global * 250 + step)
            last_step = step
            
        plt.figure(figsize=(10, 6))
        plt.plot(global_steps, data['loss'], marker='o', markersize=2, linestyle='-', alpha=0.7)
        plt.title('MSE Loss Curve - Qwen 3.5 4B Raw Distillation')
        plt.xlabel('Global Step (Batch Size=1, Acc=8)')
        plt.ylabel('MSE Loss')
        plt.grid(True, which='both', linestyle='--', alpha=0.5)
        
        # Add epoch markers
        for i in range(1, current_global + 1):
            plt.axvline(x=i*250, color='r', linestyle='--', alpha=0.3, label=f'Epoch {i}')
            
        plt.tight_layout()
        plt.savefig('/scratch/tsa5252/takehome_20260128/results/loss_curve.png')
        print("Plot saved to results/loss_curve.png")
    except Exception as e:
        print(f"Error plotting: {e}")

if __name__ == "__main__":
    main()
