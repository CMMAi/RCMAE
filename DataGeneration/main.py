import numpy as np
import random
import os
import shutil
import random
import generate_structure as generate_Structure
import generate_xlsx_e2k
import design_space
import generate_OpenSees
import calculate_PH
import time

# ------------------------------------------------------------------------------------
tar_dir = "/path/to/raw_frames/full_dynamic_100DBE"
ground_motion_dir = "/path/to/ground_motion/scaled/GroundMotions_World_non_pulse_processed_100DBE_scaled"
num = 100

# set the design space
# story: 11~20F
story_list = [i for i in range(11, 15)]
# story_list=[13]

# bay : 2~5
bay_list = [j for j in range(2, 6)]
# bay_list = [3]

# span lengths : 600, 800, 1000cm
span_lengths_list = [600, 800, 1000]
# span_lengths_list = [800]

# section dictionary defined at design_space
fc_dict = design_space.fc
column_size_dict = design_space.column_size
column_reinforcement_ratio_dict = design_space.column_reinforcement_ratio
beam_size_dict = design_space.beam_size
beam_reinforcement_ratio_dict = design_space.beam_reinforcement_ratio

# case :{'general', 'least', 'fixed'}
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

# generate OpenSees model and run
# modal_or_not : {'yes' or 'no'}
modal_or_not = "yes"
# dynamic_or_not : {'yes' or 'no'}
dynamic_or_not = "yes"  # run dynamic for one step to store eigen values and vectors

# --------------------------------------------------------------------------------------
if os.path.exists(tar_dir) and os.path.isdir(tar_dir):
    shutil.rmtree(tar_dir, ignore_errors=True)
    os.mkdir(tar_dir)
else:
    os.mkdir(tar_dir)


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


# assign ground motion, decide superStructure, generate files, and calculate plastic hinges
for count in range(num):

    file_name = "/model" + str(count + 1)
    tar_dir_each = tar_dir + file_name

    # generate one superStructure and its files
    generate_superstruc_and_files(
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
    )


# decide rubber bearing, transfer Structure to OpenSees model, and run modal analysis and dynamic analysis
for folders in os.listdir(tar_dir):

    tar_folder = tar_dir + "/" + folders

    if dynamic_or_not == "yes":
        # check if the model has been done before
        finish_file = tar_folder + "/Results/finish_dynamic.txt"
        if os.path.exists(finish_file) == False:
            generate_OpenSees.generate_OP(
                tar_folder,
                load_per_area,
                base_load_per_area,
                rb_yes_or_no,
                modal_or_not,
                dynamic_or_not,
            )

            # check if the analysis has been done or failed after the function
            # if failed (no finish.txt file , might caused by exceeding time limitation or convergence failed), then regenerate a new model and run it
            # until it success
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
                    modal_or_not,
                    dynamic_or_not,
                )

            print(f"-----------finish {folders} ---------------------------------")

        else:
            print(f"The dynamic analysis of {folders} has already been done!")
    else:
        generate_OpenSees.generate_OP(
            tar_folder,
            load_per_area,
            base_load_per_area,
            rb_yes_or_no,
            modal_or_not,
            dynamic_or_not,
        )
