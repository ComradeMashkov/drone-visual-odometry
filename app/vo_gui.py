from cProfile import label
import tkinter as tk
import cv2, csv
from scipy.spatial.transform import Rotation
import time
from tkinter import ttk
from tkinter import messagebox
from tkinter import filedialog
from functools import partial
import numpy as np
import os
import queue
from tkinter.ttk import Progressbar
import threading
import matplotlib.pyplot as plt
from core import visual_odometry
from core.plot_param import regression


class VOApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Visual Odometry")
        self.root.geometry("920x560")
        self.root.minsize(860, 520)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        style = ttk.Style()
        style.theme_use("clam")

        # Selected data folder path
        self.data_folder_path = tk.StringVar()

        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=1)

        self.option_frame_left = ttk.LabelFrame(main, text="Dataset and Runtime", padding=14)
        self.option_frame_left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=(0, 10))

        self.option_frame_right = ttk.LabelFrame(main, text="Parameters and Controls", padding=14)
        self.option_frame_right.grid(row=0, column=1, sticky="nsew", padx=(10, 0), pady=(0, 10))

        self.progress_label = ttk.Label(self.option_frame_left, text="Progress")
        self.progress_label.grid(row=0, column=0, sticky="w", pady=(0, 6))

        self.progress_var = tk.DoubleVar()
        self.progress_bar = Progressbar(self.option_frame_left, length=300, mode="determinate", variable=self.progress_var)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        self.percentage_label = ttk.Label(self.option_frame_left, text="Progress: 0%")
        self.percentage_label.grid(row=2, column=0, sticky="w")

        self.speed_label = ttk.Label(self.option_frame_left, text="Speed: 0.00 Frames/sec")
        self.speed_label.grid(row=2, column=1, sticky="e")

        ttk.Separator(self.option_frame_left, orient="horizontal").grid(row=3, column=0, columnspan=2, sticky="ew", pady=10)

        ttk.Label(self.option_frame_left, text="Tello DJI").grid(row=4, column=0, sticky="w", pady=4)
        self.option1_var = tk.StringVar()
        self.option1_combo = ttk.Combobox(self.option_frame_left, textvariable=self.option1_var, state="readonly", width=16)
        self.option1_combo.grid(row=4, column=1, sticky="e", pady=4)
        self.option1_combo["values"] = ("line",)
        self.option1_combo.current(0)

        ttk.Label(self.option_frame_left, text="KITTI").grid(row=5, column=0, sticky="w", pady=4)
        self.option2_var = tk.StringVar()
        self.option2_combo = ttk.Combobox(self.option_frame_left, textvariable=self.option2_var, state="readonly", width=16)
        self.option2_combo.grid(row=5, column=1, sticky="e", pady=4)
        self.option2_combo["values"] = ("c-curve", "line")

        ttk.Button(self.option_frame_left, text="Clear Selection", command=self.clear_option_selection).grid(
            row=6, column=0, columnspan=2, sticky="ew", pady=(10, 10)
        )

        self.switch_state = True
        self.toggle_button = ttk.Button(self.option_frame_left, text="Mode: STATIC", command=self.toggle_switch)
        self.toggle_button.grid(row=7, column=0, sticky="ew")
        self.switch_label = tk.Label(self.option_frame_left, text="ON", bg="green", fg="white", width=10)
        self.switch_label.grid(row=7, column=1, sticky="e")
        self.update_switch_label()

        # Parameters
        param_frame = ttk.Frame(self.option_frame_right)
        param_frame.grid(row=0, column=0, columnspan=3, sticky="nsew")
        param_frame.columnconfigure(1, weight=1)

        initial_param1 = 500
        initial_param2 = 5
        initial_param3 = 5
        initial_param4 = 70
        initial_param5 = 3

        ttk.Label(param_frame, text="Number of Features").grid(row=0, column=0, sticky="w", pady=4)
        self.param1_entry = ttk.Entry(param_frame, width=12)
        self.param1_entry.insert(0, initial_param1)
        self.param1_entry.grid(row=0, column=1, sticky="e", pady=4)

        ttk.Label(param_frame, text="Optical Flow Window").grid(row=1, column=0, sticky="w", pady=4)
        self.param2_entry = ttk.Entry(param_frame, width=12)
        self.param2_entry.insert(0, initial_param2)
        self.param2_entry.grid(row=1, column=1, sticky="e", pady=4)

        ttk.Label(param_frame, text="Pyramid Levels").grid(row=2, column=0, sticky="w", pady=4)
        self.param3_entry = ttk.Entry(param_frame, width=12)
        self.param3_entry.insert(0, initial_param3)
        self.param3_entry.grid(row=2, column=1, sticky="e", pady=4)

        ttk.Label(param_frame, text="Iterations").grid(row=3, column=0, sticky="w", pady=4)
        self.param4_entry = ttk.Entry(param_frame, width=12)
        self.param4_entry.insert(0, initial_param4)
        self.param4_entry.grid(row=3, column=1, sticky="e", pady=4)

        ttk.Label(param_frame, text="Inlier Threshold").grid(row=4, column=0, sticky="w", pady=4)
        self.param5_entry = ttk.Entry(param_frame, width=12)
        self.param5_entry.insert(0, initial_param5)
        self.param5_entry.grid(row=4, column=1, sticky="e", pady=4)

        ttk.Separator(self.option_frame_right, orient="horizontal").grid(row=1, column=0, columnspan=3, sticky="ew", pady=12)

        self.start_button = ttk.Button(self.option_frame_right, text="Start VO", command=self.start_vo)
        self.start_button.grid(row=2, column=0, sticky="ew", padx=(0, 6))

        self.pause_button = ttk.Button(self.option_frame_right, text="Pause", command=self.pause_vo, state=tk.DISABLED)
        self.pause_button.grid(row=2, column=1, sticky="ew", padx=3)

        self.stop_button = ttk.Button(self.option_frame_right, text="Stop", command=self.stop_vo, state=tk.DISABLED)
        self.stop_button.grid(row=2, column=2, sticky="ew", padx=(6, 0))

        self.status_label = ttk.Label(main, text="Status: Ready")
        self.status_label.grid(row=1, column=0, columnspan=2, sticky="w")

        tips = ttk.LabelFrame(main, text="Quick Tips", padding=10)
        tips.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Label(tips, text="Features: больше = стабильнее, но медленнее").grid(row=0, column=0, sticky="w", padx=(0, 16))
        ttk.Label(tips, text="Window/Pyramid: повышайте при резких сдвигах").grid(row=0, column=1, sticky="w", padx=(0, 16))
        ttk.Label(tips, text="Threshold: меньше = строже фильтрация").grid(row=0, column=2, sticky="w")

        

        # Initialize thread variables
        self.vo_thread = None
        self.q = None
        self.analysis_payload = None
        self.pause_event = threading.Event()
        self.stop_event = threading.Event()
        self.running = False
        self.pause = False
        self.stop = False
        self.time = time.time()
        self.folder_path = " "
        
        #self.q = queue.Queue()

        # Add more entry fields for additional parameters as needed
    def clear_option_selection(self):
        self.option1_var.set("")
        self.option2_var.set("")

    def update_progress_bar(self, progress_percent, shared_data):
        self.progress_bar['value'] = progress_percent
        speed = shared_data[2]
        self.progress_var = progress_percent
        progress_percent = "{:.0f}".format(progress_percent)
        speed = "{:.2f}".format(speed)
        self.percentage_label.config(text=f"Progress: {progress_percent}%")
        self.speed_label.config(text=f"Speed: {speed} Frames/sec")

    def toggle_switch(self):
        # global switch_state
        self.switch_state = not self.switch_state
        self.update_switch_label()

    def update_switch_label(self):
        if self.switch_state:
            self.switch_label.config(text="ON", bg="green")
            self.toggle_button.config(text="Mode: STATIC")
        else:
            self.switch_label.config(text="OFF", bg="red")
            self.toggle_button.config(text="Mode: DYNAMIC")


    def start_vo(self):
        if self.vo_thread is None or not self.vo_thread.is_alive():
            self.running = True
            self.stop = False
            self.pause = False
            self.pause_event.clear()
            self.stop_event.clear()
            self.time = time.time()
            # Create a queue
            self.q = queue.Queue()
            # print("Queue created")
            ground_truth = []
            monocular_vo = []
            param1 = self.param1_entry.get()
            param2 = self.param2_entry.get()
            param3 = self.param3_entry.get()
            param4 = self.param4_entry.get()
            param5 = self.param5_entry.get()
            # Get input parameters from entry fields

            self.start_button.config(state=tk.DISABLED)
            self.pause_button.config(state=tk.NORMAL)
            self.pause_button.config(text="Pause")
            self.stop_button.config(state=tk.NORMAL)
            self.status_label.config(text="Status: VO Running...")


            # Get selected options
            option1 = self.option1_var.get()
            option2 = self.option2_var.get()

            if option1:
                self.folder_path = "data/Tello_dataset/" + option1
            elif option2:
                self.folder_path = "data/Kitti_dataset/" + option2
            
                
            #print(folder_path)
            #print(option1,option2,option3)
            # Construct the folder path based on selected options
            #folder_path = os.path.join("vo_package", option1, option2, option3)

            # Check if the folder exists
            if not os.path.exists(self.folder_path):
                messagebox.showerror("Error", "Selected folder does not exist.")
                self.stop_vo()
                return
                
            
            # Run VO in a separate thread with input parameters
            if self.running:
                
                self.vo_thread = threading.Thread(target=self.run_vo, args=(self.q, ground_truth, monocular_vo, param1, param2, param3, param4, param5,self.folder_path))
                self.vo_thread.daemon = True
                self.vo_thread.start()
                self.poll_progress()

    def poll_progress(self):
        if not self.running:
            return
        if self.q is not None:
            try:
                while True:
                    shared_data = self.q.get_nowait()
                    progress_percent = (shared_data[0] + 1) * 100 / shared_data[1]
                    self.update_progress_bar(progress_percent, shared_data)
            except queue.Empty:
                pass

        if self.vo_thread is not None and self.vo_thread.is_alive():
            self.root.after(100, self.poll_progress)
        else:
            self.vo_finished()

    def pause_vo(self):
        if not self.running:
            return
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_button.config(text="Pause")
            self.status_label.config(text="Status: VO Running...")
        else:
            self.pause_event.set()
            self.pause_button.config(text="Resume")
            self.status_label.config(text="Status: Paused")

    def stop_vo(self):
        if self.stop:
            return
        self.running = False
        self.stop = True
        self.stop_event.set()
        self.pause_event.clear()
        self.pause_button.config(state=tk.DISABLED)
        self.pause_button.config(text="Pause")
        self.stop_button.config(state=tk.DISABLED)
        self.start_button.config(state=tk.NORMAL)
        self.progress_bar['value'] = 0
        self.percentage_label.config(text="Progress: 0%")
        self.speed_label.config(text="Speed: 0.00 Frames/sec")
        self.status_label.config(text="Status: Stopping...")
        

    def run_vo(self, q, ground_truth, monocular_vo, param1, param2, param3, param4, param5, folder_path):
        # Your Visual Odometry logic goes here
        # Example: your_vo_module.run_vo(param1, param2)
        # print("Queue is here")
        visual_odometry.main(
            q,
            folder_path,
            ground_truth,
            monocular_vo,
            int(param1),
            int(param2),
            int(param3),
            int(param4),
            float(param5),
            self.switch_state,
            self.pause_event,
            self.stop_event,
        )
        # Close OpenCV windows from the same worker thread that used imshow/waitKey.
        cv2.destroyAllWindows()
        if self.stop_event.is_set():
            return
        # plt.close('all')
        """---------------- Hand Eye Callibration -------------"""
        
        gt_3d = np.array(ground_truth)
        gt_path_3d = gt_3d[:,3:]
        gt_rot_vec = gt_3d[:,:3]
        estimated_3d = np.array(monocular_vo)
        estimated_path_3d = estimated_3d [:,3:]
        estimated_rot_vec = estimated_3d[:,:3]
        vo_to_rotate = np.copy(estimated_path_3d - gt_path_3d[0])

        # est_rot_matrix, _ = cv2.Rodrigues(estimated_rot_vec)
        # gt_rot_matrix, _ = cv2.Rodrigues(gt_rot_vec)
        rotate_matrix = []
        for i in range(len(estimated_rot_vec)):
            R, _ = cv2.Rodrigues(estimated_rot_vec[i]-gt_rot_vec[0]) 
            rotate_matrix.append(R) # for i in range(len(estimated_rot_vec))]
        # print(estimated_rot_vec[i])
        rotate_matrix = np.array(rotate_matrix)
        hec_angles = np.array([np.radians(-3.7582), np.radians(12.5854), np.radians(4.9001)])
        hec_translation = np.array([-0.9762, 7.7199, -3.6327])/100
        if "Tello" in self.folder_path:
            hec_rotation_matrix = Rotation.from_euler('xyz', [0, 190, 170], degrees=True) #cv2.Rodrigues(hec_angles)[0]
            # hec_rotation_matrix = Rotation.from_euler('xyz', [0, 180, -45], degrees=True)
        else:
            hec_rotation_matrix = Rotation.from_euler('xyz', [0, 0, 0], degrees=True)

        hec_rotation_matrix = hec_rotation_matrix.as_matrix()
        vo_to_rotate = vo_to_rotate[:,:,np.newaxis]
        vo_rotated = hec_rotation_matrix@vo_to_rotate
        rotate_matrix_ = rotate_matrix
        estimated_path_3d = np.squeeze(vo_rotated, axis=2) 
        estimated_path_3d = np.copy(estimated_path_3d + gt_path_3d[0])
        estimated_rot_vec = []
        for i in range(len(rotate_matrix_)):
            R, _ = cv2.Rodrigues(rotate_matrix_[i]) 
            estimated_rot_vec.append((R[0][0],R[1][0],R[2][0]))
        estimated_rot_vec = estimated_rot_vec + gt_rot_vec[0]
        # estimated_path_3d[1:] = estimated_path_3d[1:] # + np.array([0,0,0.18])
       
        dist_gt = np.zeros(len(gt_path_3d))
        dist_gt[1:] = np.linalg.norm(gt_path_3d[1:] - gt_path_3d[:-1], axis=1)
        for i in range(1,len(dist_gt)):
            dist_gt[i] += dist_gt[i-1] 
        dist_vo = np.linalg.norm(estimated_path_3d, axis=1)
        errors = np.linalg.norm(gt_path_3d - estimated_path_3d, axis=1)
        error_per = 100* errors[1:] / dist_gt[1:]
        rmse = np.sqrt(np.mean(np.square(errors)))
        rmse_p = np.sqrt(np.mean(np.square(error_per)))
        std = np.std(errors)
        err_max = np.max(dist_gt)
        err_min = np.min(dist_gt)
        # per_rms = 100*rmse/(err_max-err_min)
        print("RMS Error:", "{: .4f}".format(rmse)+"m"," Mean Error:", "{: .4f}".format(np.mean(errors))+"m", "Standard devistion of errors:", "{: .4f}".format(std)+"m","% RMSE:", "{: .2f}".format(rmse_p)+"%")

        self.analysis_payload = {
            "estimated_path_3d": estimated_path_3d,
            "gt_path_3d": gt_path_3d,
            "estimated_rot_vec": estimated_rot_vec,
            "gt_rot_vec": gt_rot_vec,
            "dist_gt": dist_gt,
            "errors": errors,
            "error_per": error_per,
        }

    def vo_finished(self):
        if self.stop or self.stop_event.is_set():
            self.status_label.config(text="Status: VO Stopped")
            return
        self.running = False
        self.start_button.config(state=tk.NORMAL)
        self.pause_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.DISABLED)
        self.status_label.config(text="Status: VO Finished")
        if self.analysis_payload is not None:
            payload = self.analysis_payload
            self.analysis_payload = None
            self.plot_results(payload)

    def plot_results(self, payload):
        estimated_path_3d = payload["estimated_path_3d"]
        gt_path_3d = payload["gt_path_3d"]
        estimated_rot_vec = payload["estimated_rot_vec"]
        gt_rot_vec = payload["gt_rot_vec"]
        dist_gt = payload["dist_gt"]
        errors = payload["errors"]
        error_per = payload["error_per"]

        ax = plt.figure().add_subplot(projection='3d')
        ax.plot(estimated_path_3d[:, 2], estimated_path_3d[:, 0], estimated_path_3d[:, 1], label='Визуальная одометрия')
        ax.plot(gt_path_3d[:, 2], gt_path_3d[:, 0], gt_path_3d[:, 1], label='Истинная траектория')
        ax.legend()
        ax.set_xlabel("z")
        ax.set_ylabel("x")
        ax.set_zlabel("y")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(dist_gt, errors)
        ax1.set_title('Ошибка траектории')
        ax1.set_ylabel("Ошибка, м")
        ax1.set_xlabel("Пройденная дистанция (GT), м")
        ax1.grid()

        ax2.plot(dist_gt[3:], error_per[2:])
        ax2.set_title('Относительная ошибка')
        ax2.set_ylabel("Ошибка, %")
        ax2.set_xlabel("Пройденная дистанция (GT), м")
        ax2.grid()

        gig, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(12, 5))
        estimated_rot_deg = np.degrees(estimated_rot_vec)
        gt_rot_deg = np.degrees(gt_rot_vec)

        bx1.plot(dist_gt, gt_rot_deg[:, 0], label='GT крен')
        bx1.plot(dist_gt, estimated_rot_deg[:, 0], label='VO крен')
        bx1.set_ylabel("Угол, град")
        bx1.set_xlabel("Пройденная дистанция, м")
        bx1.grid()
        bx1.legend()

        bx2.plot(dist_gt, gt_rot_deg[:, 1], label='GT тангаж')
        bx2.plot(dist_gt, estimated_rot_deg[:, 1], label='VO тангаж')
        bx2.grid()
        bx2.legend()

        bx3.plot(dist_gt, gt_rot_deg[:, 2], label='GT рыскание')
        bx3.plot(dist_gt, estimated_rot_deg[:, 2], label='VO рыскание')
        bx3.grid()
        bx3.legend()

        hig, (cx1, cx2, cx3) = plt.subplots(1, 3, figsize=(12, 5))
        err = gt_rot_deg[:, 0] - estimated_rot_deg[:, 0]
        gx, cx, pre_err = regression(dist_gt, err)
        cx1.plot(dist_gt, err, label='Ошибка')
        cx1.plot(dist_gt, pre_err, label='Линейная модель')
        cx1.set_ylabel("Ошибка вращения X, град")
        cx1.set_xlabel("Пройденная дистанция, м")
        cx1.legend()
        cx1.grid()

        err = gt_rot_deg[:, 1] - estimated_rot_deg[:, 1]
        gy, cy, pre_err = regression(dist_gt, err)
        cx2.plot(dist_gt, err, label='Ошибка')
        cx2.plot(dist_gt, pre_err, label='Линейная модель')
        cx2.set_ylabel("Ошибка вращения Y, град")
        cx2.legend()
        cx2.grid()

        err = gt_rot_deg[:, 2] - estimated_rot_deg[:, 2]
        gz, cz, pre_err = regression(dist_gt, err)
        cx3.plot(dist_gt, err, label='Ошибка')
        cx3.plot(dist_gt, pre_err, label='Линейная модель')
        cx3.set_ylabel("Ошибка вращения Z, град")
        cx3.legend()
        cx3.grid()

        print(gx, cx, gy, cy, gz, cz)
        fig.suptitle('Оценка ошибки трансляции')
        hig.suptitle('Оценка ошибки вращения')
        gig.suptitle('Сравнение углового движения')
        plt.show()

    def on_close(self):
        self.running = False
        self.stop = True
        self.stop_event.set()
        self.pause_event.clear()
        cv2.destroyAllWindows()
        plt.close("all")
        self.root.quit()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = VOApp(root)
    root.mainloop()
