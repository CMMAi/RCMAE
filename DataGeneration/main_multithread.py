import numpy as np
import random
import os
import shutil
import random
import generate_Structure
import generate_xlsx_e2k
import design_space
import generate_OpenSees
import calculate_PH
import sys
import time
import threading
import multiprocessing
from multiprocessing import Semaphore
from multiprocessing import Manager


from concurrent.futures import ProcessPoolExecutor

# ------------------------------------------------------------------------------------
tar_dir = "/path/to/datasets/graph_representation/RC_fixed"
ground_motion_dir = "/path/to/ground_motion/scaled/gm_test"
num = 50000
# set the design space
# story: 11~15F
story_list = [i for i in range(11, 16)]

# bay : 2~4
bay_list = [j for j in range(2, 5)]

# span lengths : 600, 800, 1000cm
span_lengths_list = [600, 800, 1000]

# section dictionary defined at design_space
fc_dict = design_space.fc
column_size_dict = design_space.column_size
column_reinforcement_ratio_dict = design_space.column_reinforcement_ratio
beam_size_dict = design_space.beam_size
beam_reinforcement_ratio_dict = design_space.beam_reinforcement_ratio

# case :{'general', 'least'}
case = "fixed"

# sampling_method : {'uniform', 'random'}
sampling_method = "uniform"
if case == "least":
    sampling_method = "random"

# load per area of floors above 2F
load_per_area = 0.10
# load per area of base
base_load_per_area = 0.10

# rubber bearing or not
# rb_yes_or_no : {'yes' or 'no'}
rb_yes_or_no = "no"

# natural rubber bearing or not
# nrb_or_not : {'yes' or 'no'}
nrb_or_not = "no"

# define rubber bearing design space
# Qd : 3%W ~ 9%W (in unit %)
qd_list = np.linspace(3, 9, 10)
# T2 : 3.0 ~ 4.5 (sec)
T2_list = np.linspace(3, 4.5, 10)
# damping ratio : {0, 0.05, 0.1, 0.15}
d_r_list = [0, 0.05, 0.1, 0.15]
# the component of velocity for damper :{ 0.4, 0.7, 1.0}
alpha_list = [0.4, 0.7, 1]

# generate OpenSees model and run
# modal_or_not : {'yes' or 'no'}
modal_or_not = "yes"
# dynamic_or_not : {'yes' or 'no'}
dynamic_or_not = "yes"

# --------------------------------------------------------------------------------------


def generate_superstruc_and_files(
    tar_dir_each,
    ground_motion_dir,
    story_list,
    bay_list,
    span_lengths_list,
    fc_dict,
    column_size_dict,
    column_reinforcement_ratio_dict,
    beam_size_dict,
    beam_reinforcement_ratio_dict,
    case,
    sampling_method,
    num,
    count,
):

    # assign ground motion from folder ground_motion_dir
    generate_Structure.assign_ground_motion(tar_dir_each, ground_motion_dir)

    # decide Structure frame
    (
        x_g,
        y_g,
        z_g,
        fc,
        x_b_s,
        y_b_s,
        o_c_s,
        i_c_s,
        x_b_r_r,
        y_b_r_r,
        o_c_r_r,
        i_c_r_r,
    ) = generate_Structure.decide_Structure_frame(
        story_list,
        bay_list,
        span_lengths_list,
        fc_dict,
        column_size_dict,
        column_reinforcement_ratio_dict,
        beam_size_dict,
        beam_reinforcement_ratio_dict,
        tar_dir_each,
        case,
        num,
        count,
        sampling_method,
    )

    # generate the Structure frame for Etabs and OpenSees
    (
        n_d,
        p_h_n_d,
        m_n_d,
        x_b_d,
        y_b_d,
        i_c_d,
        o_c_d,
        x_b_w_p_d,
        y_b_w_p_d,
        i_c_w_p_d,
        o_c_w_p_d,
    ) = generate_Structure.generate_Structure_frame(
        x_g, y_g, z_g, tar_dir_each, end_2_ph_per=5, col_ph_per=1 / 2
    )

    # generate Etabs model in e2k file (should be done with function [decide_structrue_frame] )
    generate_xlsx_e2k.generate_e2k_files(
        tar_dir_each,
        x_g,
        y_g,
        z_g,
        fc,
        x_b_s,
        y_b_s,
        o_c_s,
        i_c_s,
        x_b_r_r,
        y_b_r_r,
        o_c_r_r,
        i_c_r_r,
        x_b_d,
        y_b_d,
        i_c_d,
        o_c_d,
        load_per_area,
        base_load_per_area,
    )

    # calculate plastic hinges
    e2k_file = tar_dir_each + "/etabs_model.e2k"
    out_column_size_file = tar_dir_each + "/Section/out_column_size.txt"
    inn_column_size_file = tar_dir_each + "/Section/inn_column_size.txt"
    x_beam_size_file = tar_dir_each + "/Section/x_beam_size.txt"
    y_beam_size_file = tar_dir_each + "/Section/y_beam_size.txt"
    calculate_PH.PH_calculation(
        tar_dir_each,
        e2k_file,
        out_column_size_file,
        inn_column_size_file,
        x_beam_size_file,
        y_beam_size_file,
        load_per_area,
    )


def run_single_dynamic_analysis(arg):
    tar_folder = arg[0]
    load_per_area = arg[1]
    base_load_per_area = arg[2]
    rb_yes_or_no = arg[3]
    nrb_or_not = arg[4]
    qd_list = arg[5]
    T2_list = arg[6]
    d_r_list = arg[7]
    alpha_list = arg[8]
    modal_or_not = arg[9]
    dynamic_or_not = arg[10]
    generate_OpenSees.generate_OP(
        tar_folder,
        load_per_area,
        base_load_per_area,
        rb_yes_or_no,
        nrb_or_not,
        qd_list,
        T2_list,
        d_r_list,
        alpha_list,
        modal_or_not,
        dynamic_or_not,
    )

    # check if the analysis has been done or failed after the function
    # if failed (no finish.txt file , might caused by exceeding time limitation or convergence failed), then regenerate a new model and run it
    # until it success
    finish_file = tar_folder + "/Results/finish_dynamic.txt"
    while os.path.exists(finish_file) == False:
        # remove the folder first and make it
        shutil.rmtree(tar_folder, ignore_errors=True)
        os.mkdir(tar_folder)
        sampling_method = "random"
        num = 1
        count = 1
        generate_superstruc_and_files(
            tar_folder,
            ground_motion_dir,
            story_list,
            bay_list,
            span_lengths_list,
            fc_dict,
            column_size_dict,
            column_reinforcement_ratio_dict,
            beam_size_dict,
            beam_reinforcement_ratio_dict,
            case,
            sampling_method,
            num,
            count,
        )
        generate_OpenSees.generate_OP(
            tar_folder,
            load_per_area,
            base_load_per_area,
            rb_yes_or_no,
            nrb_or_not,
            qd_list,
            T2_list,
            d_r_list,
            alpha_list,
            modal_or_not,
            dynamic_or_not,
        )

    folders = tar_dir.split("/")[-1]
    print(f"-----------finish {folders} ---------------------------------")


# callback for completed tasks
def task_complete_callback(future):
    # release the semaphore
    semaphore.release()


# proxy for submitting tasks that imposes a limit on the queue size
def submit_proxy(function, *args):

    # acquire the semaphore, blocks if occupied
    semaphore.acquire()
    print("submit")
    # submit the task normally
    future = executor.submit(function, *args)
    # add the custom done callback
    future.add_done_callback(task_complete_callback)
    # task_complete_callback(future)
    return future


def work(arg):

    tar_folder = arg[0]
    load_per_area = arg[1]
    base_load_per_area = arg[2]
    rb_yes_or_no = arg[3]
    nrb_or_not = arg[4]
    qd_list = arg[5]
    T2_list = arg[6]
    d_r_list = arg[7]
    alpha_list = arg[8]
    modal_or_not = arg[9]
    dynamic_or_not = arg[10]

    ground_motion_dir = arg[11]
    story_list = arg[12]
    bay_list = arg[13]
    span_lengths_list = arg[14]
    fc_dict = arg[15]
    column_size_dict = arg[16]
    column_reinforcement_ratio_dict = arg[17]
    beam_size_dict = arg[18]
    beam_reinforcement_ratio_dict = arg[19]
    case = arg[20]
    sampling_method = arg[21]
    num = arg[22]
    count = arg[23]

    args = arg[0:11]

    generate_superstruc_and_files(
        tar_folder,
        ground_motion_dir,
        story_list,
        bay_list,
        span_lengths_list,
        fc_dict,
        column_size_dict,
        column_reinforcement_ratio_dict,
        beam_size_dict,
        beam_reinforcement_ratio_dict,
        case,
        sampling_method,
        num,
        count,
    )

    run_single_dynamic_analysis(args)


# entry point
if __name__ == "__main__":
    if os.path.exists(tar_dir) and os.path.isdir(tar_dir):
        shutil.rmtree(tar_dir, ignore_errors=True)
        os.mkdir(tar_dir)
    else:
        os.mkdir(tar_dir)
    len_argv = len(sys.argv)
    if len_argv >= 2:
        thread_quota = int(sys.argv[1])
        print(f"thread quota : {thread_quota}")
        # create a manager for sharing the semaphore
        with Manager() as manager:
            # semaphore to limit the queue size to the pool
            semaphore = manager.Semaphore(thread_quota)
            # create the process pool

            with ProcessPoolExecutor(thread_quota) as executor:
                # submit many tasks
                futures = []
                for count in range(num):
                    file_name = "/model" + str(count + 1)
                    tar_dir_each = tar_dir + file_name
                    arg = [
                        tar_dir_each,
                        load_per_area,
                        base_load_per_area,
                        rb_yes_or_no,
                        nrb_or_not,
                        qd_list,
                        T2_list,
                        d_r_list,
                        alpha_list,
                        modal_or_not,
                        dynamic_or_not,
                        ground_motion_dir,
                        story_list,
                        bay_list,
                        span_lengths_list,
                        fc_dict,
                        column_size_dict,
                        column_reinforcement_ratio_dict,
                        beam_size_dict,
                        beam_reinforcement_ratio_dict,
                        case,
                        sampling_method,
                        num,
                        count,
                    ]
                    futures += [submit_proxy(work, arg)]
