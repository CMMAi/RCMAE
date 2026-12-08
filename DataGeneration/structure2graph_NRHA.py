import torch
from torch_geometric.data import Data
import os
from os.path import join
from multiprocessing import Pool
import time
import json
import pandas as pd
import numpy as np
from math import floor, ceil
import generate_OpenSees
import generate_xlsx_e2k
import e2k_lookup
import shutil


def generate(args):

    (
        target_dir,
        structure_dir,
        new_target_dir,
        base_load_per_area,
        load_per_area,
        col_ph_per,
    ) = args

    model_path = os.path.join(target_dir, structure_dir)

    print(f"Generating {target_dir}/{structure_dir} structure graph")

    section_dir = model_path + "/Section"
    structure_dir = model_path + "/Structure"
    result_dir = model_path + "/Results"

    # read etabs e2k file
    e2k_file = model_path + "/etabs_model.e2k"
    x_grid, y_grid, points, beam_lines, column_lines = generate_OpenSees.read_e2k(
        e2k_file
    )

    hinges_properties_file = structure_dir + "/hinges_properties.txt"
    if os.path.exists(hinges_properties_file) == False:
        raise Exception("no hinges properties file!")

    else:
        with open(hinges_properties_file, newline="") as jsonfile:
            hinges_properties = json.load(jsonfile)

    # assign files
    ph_node_file = structure_dir + "/ph_node.txt"
    x_grid_file = structure_dir + "/x_grid.txt"
    y_grid_file = structure_dir + "/y_grid.txt"
    z_grid_file = structure_dir + "/z_grid.txt"

    inner_column_file = structure_dir + "/inner_column.txt"
    outer_column_file = structure_dir + "/outer_column.txt"
    inner_column_ph_file = structure_dir + "/inner_column_w_ph.txt"
    outer_column_ph_file = structure_dir + "/outer_column_w_ph.txt"
    x_beam_file = structure_dir + "/x_beam.txt"
    y_beam_file = structure_dir + "/y_beam.txt"
    x_beam_ph_file = structure_dir + "/x_beam_w_ph.txt"
    y_beam_ph_file = structure_dir + "/y_beam_w_ph.txt"

    out_column_size_file = section_dir + "/out_column_size.txt"
    inn_column_size_file = section_dir + "/inn_column_size.txt"
    x_beam_size_file = section_dir + "/x_beam_size.txt"
    y_beam_size_file = section_dir + "/y_beam_size.txt"
    fc_file = section_dir + "/fc.txt"

    modal_file = result_dir + "/ModalAnalysisReport.txt"
    eigen1_file = result_dir + "/FrameNode/eigen1.csv"
    eigen2_file = result_dir + "/FrameNode/eigen2.csv"
    eigen3_file = result_dir + "/FrameNode/eigen3.csv"
    frame_node_acc_file = result_dir + "/FrameNode/acc.csv"
    frame_node_vel_file = result_dir + "/FrameNode/vel.csv"
    frame_node_dis_file = result_dir + "/FrameNode/dis.csv"
    inn_col_force_file = result_dir + "/InnColElement/force.csv"
    out_col_force_file = result_dir + "/OutColElement/force.csv"
    xbeam_ph_force_file = result_dir + "/XBeamElement/force.csv"
    ybeam_ph_force_file = result_dir + "/YBeamElement/force.csv"

    # check file exists
    if os.path.exists(ph_node_file) == False:
        raise Exception("no such nodes including plastic hinges file!")

    if os.path.exists(modal_file) == False:
        raise Exception("no modal properties file!")

    if os.path.exists(eigen1_file) == False:
        print(eigen1_file)
        raise Exception("no eigen1.csv file!")

    if os.path.exists(eigen2_file) == False:
        raise Exception("no eigen2.csv file!")

    if os.path.exists(eigen3_file) == False:
        raise Exception("no eigen3.csv file!")

    if os.path.exists(x_grid_file) == False:
        raise Exception("no such x grid file!")

    if os.path.exists(y_grid_file) == False:
        raise Exception("no such y grid file!")

    if os.path.exists(z_grid_file) == False:
        raise Exception("no such z grid file!")

    if os.path.exists(fc_file) == False:
        raise Exception("no such fc file!")

    if os.path.exists(out_column_size_file) == False:
        raise Exception("no out_column_size file!")

    if os.path.exists(inn_column_size_file) == False:
        raise Exception("no inn_column_size file!")

    if os.path.exists(x_beam_size_file) == False:
        raise Exception("no x_beam_size file!")

    if os.path.exists(y_beam_size_file) == False:
        raise Exception("no y_beam_size file!")

    if os.path.exists(inner_column_ph_file) == False:
        raise Exception("no such inner column with plastic hinges file!")

    if os.path.exists(outer_column_ph_file) == False:
        raise Exception("no such outer column with plastic hinges file!")

    if os.path.exists(inner_column_file) == False:
        raise Exception("no such inner column file!")

    if os.path.exists(outer_column_file) == False:
        raise Exception("no such outer column file!")

    if os.path.exists(x_beam_file) == False:
        raise Exception("no such x beam file!")

    if os.path.exists(y_beam_file) == False:
        raise Exception("no such y beam file!")

    if os.path.exists(frame_node_acc_file) == False:
        raise Exception("no FrameNode/acc.csv file!")

    if os.path.exists(frame_node_vel_file) == False:
        raise Exception("no FrameNode/vel.csv file!")

    if os.path.exists(frame_node_dis_file) == False:
        raise Exception("no FrameNode/dis.csv file!")

    if os.path.exists(inn_col_force_file) == False:
        raise Exception("no Results/InnColElement/force.csv file!")

    if os.path.exists(out_col_force_file) == False:
        raise Exception("no Results/OutColElement/force.csv file!")

    if os.path.exists(xbeam_ph_force_file) == False:
        raise Exception("no Results/XBeamElement/force.csv file!")

    if os.path.exists(ybeam_ph_force_file) == False:
        raise Exception("no Results/YBeamElement/force.csv file!")

    # read files
    with open(ph_node_file, newline="") as jsonfile:
        ph_node_file_dict = json.load(jsonfile)
    modal_results_open = open(modal_file, "r").readlines()
    eigen1_df = pd.read_csv(eigen1_file)
    eigen2_df = pd.read_csv(eigen2_file)
    eigen3_df = pd.read_csv(eigen3_file)

    x_grid_open = open(x_grid_file, "r").read()
    x_grid = x_grid_open.split(" ")
    pop_list = []
    for j in range(len(x_grid)):
        if x_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        x_grid.pop(i)

    y_grid_open = open(y_grid_file, "r").read()
    y_grid = y_grid_open.split(" ")
    pop_list = []
    for j in range(len(y_grid)):
        if y_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        y_grid.pop(i)

    z_grid_open = open(z_grid_file, "r").read()
    z_grid = z_grid_open.split(" ")
    pop_list = []
    for j in range(len(z_grid)):
        if z_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        z_grid.pop(i)

    with open(out_column_size_file, newline="") as jsonfile:
        outer_column_size = json.load(jsonfile)

    with open(inn_column_size_file, newline="") as jsonfile:
        inner_column_size = json.load(jsonfile)

    with open(x_beam_size_file, newline="") as jsonfile:
        x_beam_size = json.load(jsonfile)

    with open(y_beam_size_file, newline="") as jsonfile:
        y_beam_size = json.load(jsonfile)

    with open(fc_file, newline="") as jsonfile:
        fc_dict = json.load(jsonfile)

    with open(inner_column_ph_file, newline="") as jsonfile:
        inner_column_ph_dict = json.load(jsonfile)

    with open(outer_column_ph_file, newline="") as jsonfile:
        outer_column_ph_dict = json.load(jsonfile)

    with open(inner_column_file, newline="") as jsonfile:
        inner_column_dict = json.load(jsonfile)

    with open(outer_column_file, newline="") as jsonfile:
        outer_column_dict = json.load(jsonfile)

    with open(x_beam_file, newline="") as jsonfile:
        x_beam_dict = json.load(jsonfile)

    with open(y_beam_file, newline="") as jsonfile:
        y_beam_dict = json.load(jsonfile)

    # node
    node_count = 0
    # node_dict : {node_name (N_floor_xgrid_ygrid_000):[ node count, etabs points, opensees node tag, x grid num,y grid num, floor num, x, y, z, eigen1, eigen2, eigen3, mass]}
    node_dict = {}
    floor_nums = []
    edge_attr = []
    edge_i, edge_j = [], []

    for node_name in ph_node_file_dict.keys():

        etabs_point = None
        opensees_node_tag = int(ph_node_file_dict[node_name][0])
        x_grid_num = int(node_name.split("_")[2])
        y_grid_num = int(node_name.split("_")[3])
        floor_num = int(node_name.split("_")[1])
        node_last = node_name.split("_")[-1]

        if node_last == "000":
            floor_nums += [int(floor_num)]
            x = float(ph_node_file_dict[node_name][1])
            y = float(ph_node_file_dict[node_name][2])
            z = float(ph_node_file_dict[node_name][3])
            # print(f'x: {x}, y: {y}, z: {z}')
            # exact (x, y) match only (the old code also accepted (y, x), last match won;
            # etabs_point is not used further, see e2k_lookup.py)
            etabs_point = e2k_lookup.find_point(points, x, y, cast=float)

            if etabs_point == None:
                raise ValueError(
                    "nodes from ph_node.txt has no relative points from etabs_model.e2k file"
                )

            # extract eigen values for every nodes
            dof1_col_name = str(opensees_node_tag) + "dof1"
            dof2_col_name = str(opensees_node_tag) + "dof2"
            dof6_col_name = str(opensees_node_tag) + "dof6"

            eigen1 = []
            eigen2 = []
            eigen3 = []

            for col_name in [dof1_col_name, dof2_col_name, dof6_col_name]:
                eigen1_value = eigen1_df[col_name].tolist()[0]
                eigen2_value = eigen2_df[col_name].tolist()[0]
                eigen3_value = eigen3_df[col_name].tolist()[0]
                eigen1 += [float(eigen1_value)]
                eigen2 += [float(eigen2_value)]
                eigen3 += [float(eigen3_value)]

            # nodal mass for every node
            story_name = str(floor_num) + "F"

            if floor_num == 1:
                load = base_load_per_area
            else:
                load = load_per_area
            x_grid = list(map(int, x_grid))
            y_grid = list(map(int, y_grid))
            z_grid = list(map(int, z_grid))
            mass = (
                generate_xlsx_e2k.tributary_area_load(
                    x_grid_num,
                    y_grid_num,
                    x_grid,
                    y_grid,
                    z_grid,
                    load,
                    story_name,
                    x_beam_size,
                    y_beam_size,
                    outer_column_size,
                    inner_column_size,
                )
                / 980.665
            )

            node_dict[node_name] = [
                node_count,
                etabs_point,
                opensees_node_tag,
                x_grid_num,
                y_grid_num,
                floor_num,
                x,
                y,
                z,
                eigen1,
                eigen2,
                eigen3,
                mass,
            ]
            node_count += 1

        # general model frame
        x_span_number = len(x_grid) - 1
        y_span_number = len(y_grid) - 1
        floor_number = len(z_grid) - 1

        grid_num = torch.tensor([x_span_number, y_span_number, floor_number])

        # extract modal periods
        for line in modal_results_open:
            contents = line.replace("\n", "").split(" ")
            pop_list = []
            for i in range(len(contents)):
                if contents[i] == "":
                    pop_list += [i]
            pop_list.reverse()
            for j in pop_list:
                contents.pop(j)

            if len(contents) == 0:
                continue
            elif contents[0] == "1" and len(contents) == 5:
                first_mode_T = float(contents[4])

            elif contents[0] == "2" and len(contents) == 5:
                second_mode_T = float(contents[4])

            elif contents[0] == "3" and len(contents) == 5:
                third_mode_T = float(contents[4])

    # edge
    # extract acc vel dis from node tag
    # Acceleration
    acc_df = pd.read_csv(frame_node_acc_file)
    acc_df = check_results_equal_timestep(acc_df)
    # Velocity
    vel_df = pd.read_csv(frame_node_vel_file)
    vel_df = check_results_equal_timestep(vel_df)
    # Displacement
    dis_df = pd.read_csv(frame_node_dis_file)
    dis_df = check_results_equal_timestep(dis_df)

    timestep = len(acc_df)

    innColForce_df = pd.read_csv(inn_col_force_file)
    innColForce_df = check_results_equal_timestep(innColForce_df)
    outColForce_df = pd.read_csv(out_col_force_file)
    outColForce_df = check_results_equal_timestep(outColForce_df)
    xBeamPHForce_df = pd.read_csv(xbeam_ph_force_file)
    xBeamPHForce_df = check_results_equal_timestep(xBeamPHForce_df)
    yBeamPHForce_df = pd.read_csv(ybeam_ph_force_file)
    yBeamPHForce_df = check_results_equal_timestep(yBeamPHForce_df)

    # Get Force
    # First create Rigid Zones
    RigidZones = {}
    for node_name in node_dict.keys():
        RigidZones[node_name] = RigidZone(node_name=node_name, timestep=timestep)

    # inner column only extract elasticBeamColumn part
    for inner_col_name in inner_column_dict.keys():
        hinges_floor = col_ph_per * floor_number
        if floor_num <= hinges_floor - 1:
            inner_col_tag = int(inner_column_dict[inner_col_name][6]) + 1
        else:
            inner_col_tag = int(inner_column_dict[inner_col_name][6])

        inner_col_node1_tag = int(inner_column_dict[inner_col_name][7])
        inner_col_node2_tag = int(inner_column_dict[inner_col_name][8])
        floor_num = int(inner_col_name.split("_")[1])
        x = float(inner_column_dict[inner_col_name][0])
        y = float(inner_column_dict[inner_col_name][1])
        floor_name = str(floor_num) + "F"

        member_length = float(z_grid[floor_num])
        fc = fc_dict[floor_name]
        b = inner_column_size[floor_name][0]
        d = inner_column_size[floor_name][1]
        is_beam = 0
        is_column = 1
        is_lrb = 0
        is_nrb = 0
        is_vd = 0

        # exact (x, y) match only; the old code also accepted the transposed point (y, x) and the last
        # match won, giving members another member's hinge properties (see e2k_lookup.py)
        point_name = int(e2k_lookup.find_point(points, x, y))
        col_name = e2k_lookup.find_column_line(column_lines, point_name)

        specific_col_name = floor_name + col_name
        Mn = float(hinges_properties[specific_col_name][1])
        My = float(hinges_properties[specific_col_name][2])
        Mn_neg = Mn
        mom_B = My / Mn
        mom_C = 1
        mom_D = 1
        mom_E = 0
        rot_B = 0
        rot_C = float(hinges_properties[specific_col_name][3])
        rot_D = float(hinges_properties[specific_col_name][4])
        rot_E = float(hinges_properties[specific_col_name][5])

        Qd = 0
        K2 = 0
        alpha_rb = 0

        Cd = 0
        alpha_vd = 0

        member_edge_attr = [
            member_length,
            is_beam,
            is_column,
            is_lrb,
            is_nrb,
            is_vd,
            fc,
            b,
            d,
            Mn,
            Mn_neg,
            mom_B,
            mom_D,
            mom_E,
            rot_C,
            rot_D,
            Qd,
            K2,
            alpha_rb,
            Cd,
            alpha_vd,
        ]

        edge_attr.append(member_edge_attr)
        edge_attr.append(member_edge_attr)

        node1, node2 = None, None
        for node in node_dict.keys():
            # print(node_dict[node][2],inner_col_node1_tag)
            if node_dict[node][2] == inner_col_node1_tag:
                node1 = int(node_dict[node][0])
                node1_name = node
            if node_dict[node][2] == inner_col_node2_tag:
                node2 = int(node_dict[node][0])
                node2_name = node
        if node1 == None or node2 == None:
            raise ValueError(f"inner column {inner_col_name} node not found")

        edge_i.append(node1)
        edge_j.append(node2)
        edge_i.append(node2)
        edge_j.append(node1)

        # extract value from force file
        for time_index in range(timestep):
            RigidZones[node1_name].face_dict["z_p"]["momentY"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof4"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["momentZ"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof5"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["axialX"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof3"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["shearY"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof1"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["shearZ"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof2"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["fc"] = fc
            RigidZones[node1_name].face_dict["z_p"]["b"] = b
            RigidZones[node1_name].face_dict["z_p"]["d"] = d
            RigidZones[node1_name].face_dict["z_p"]["length"] = member_length
            RigidZones[node1_name].face_dict["z_p"]["Mn"] = Mn
            RigidZones[node1_name].face_dict["z_p"]["Mn_neg"] = Mn_neg
            RigidZones[node1_name].face_dict["z_p"]["mom_B"] = mom_B
            RigidZones[node1_name].face_dict["z_p"]["mom_D"] = mom_D
            RigidZones[node1_name].face_dict["z_p"]["mom_E"] = mom_E
            RigidZones[node1_name].face_dict["z_p"]["rot_C"] = rot_C
            RigidZones[node1_name].face_dict["z_p"]["rot_D"] = rot_D

            RigidZones[node2_name].face_dict["z_n"]["momentY"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof4"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["momentZ"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof5"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["axialX"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof3"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["shearY"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof1"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["shearZ"][time_index] = float(
                innColForce_df[str(inner_col_tag) + "dof2"][time_index]
            )

            RigidZones[node2_name].face_dict["z_n"]["fc"] = fc
            RigidZones[node2_name].face_dict["z_n"]["b"] = b
            RigidZones[node2_name].face_dict["z_n"]["d"] = d
            RigidZones[node2_name].face_dict["z_n"]["length"] = member_length
            RigidZones[node2_name].face_dict["z_n"]["Mn"] = Mn
            RigidZones[node2_name].face_dict["z_n"]["Mn_neg"] = Mn_neg
            RigidZones[node2_name].face_dict["z_n"]["mom_B"] = mom_B
            RigidZones[node2_name].face_dict["z_n"]["mom_D"] = mom_D
            RigidZones[node2_name].face_dict["z_n"]["mom_E"] = mom_E
            RigidZones[node2_name].face_dict["z_n"]["rot_C"] = rot_C
            RigidZones[node2_name].face_dict["z_n"]["rot_D"] = rot_D

    # outer column only extract elasticBeamColumn part
    for outer_col_name in outer_column_dict.keys():
        hinges_floor = col_ph_per * floor_number
        if floor_num <= hinges_floor - 1:
            outer_col_tag = int(outer_column_dict[outer_col_name][6]) + 1
        else:
            outer_col_tag = int(outer_column_dict[outer_col_name][6])

        outer_col_node1_tag = int(outer_column_dict[outer_col_name][7])
        outer_col_node2_tag = int(outer_column_dict[outer_col_name][8])
        floor_num = int(outer_col_name.split("_")[1])
        x = float(outer_column_dict[outer_col_name][0])
        y = float(outer_column_dict[outer_col_name][1])
        floor_name = str(floor_num) + "F"

        member_length = float(z_grid[floor_num])
        fc = fc_dict[floor_name]
        b = outer_column_size[floor_name][0]
        d = outer_column_size[floor_name][1]
        is_beam = 0
        is_column = 1
        is_lrb = 0
        is_nrb = 0
        is_vd = 0

        # exact (x, y) match only; the old code also accepted the transposed point (y, x) and the last
        # match won, giving members another member's hinge properties (see e2k_lookup.py)
        point_name = int(e2k_lookup.find_point(points, x, y))
        col_name = e2k_lookup.find_column_line(column_lines, point_name)

        specific_col_name = floor_name + col_name
        Mn = float(hinges_properties[specific_col_name][1])
        My = float(hinges_properties[specific_col_name][2])
        Mn_neg = Mn
        mom_B = My / Mn
        mom_C = 1
        mom_D = 1
        mom_E = 0
        rot_B = 0
        rot_C = float(hinges_properties[specific_col_name][3])
        rot_D = float(hinges_properties[specific_col_name][4])
        rot_E = float(hinges_properties[specific_col_name][5])

        Qd = 0
        K2 = 0
        alpha_rb = 0

        Cd = 0
        alpha_vd = 0

        member_edge_attr = [
            member_length,
            is_beam,
            is_column,
            is_lrb,
            is_nrb,
            is_vd,
            fc,
            b,
            d,
            Mn,
            Mn_neg,
            mom_B,
            mom_D,
            mom_E,
            rot_C,
            rot_D,
            Qd,
            K2,
            alpha_rb,
            Cd,
            alpha_vd,
        ]

        edge_attr.append(member_edge_attr)
        edge_attr.append(member_edge_attr)

        node1, node2 = None, None
        for node in node_dict.keys():
            if node_dict[node][2] == outer_col_node1_tag:
                node1 = int(node_dict[node][0])
                node1_name = node
            if node_dict[node][2] == outer_col_node2_tag:
                node2 = int(node_dict[node][0])
                node2_name = node
        if node1 == None or node2 == None:
            raise ValueError(f"outer column {outer_col_name} node not found")

        edge_i.append(node1)
        edge_j.append(node2)
        edge_i.append(node2)
        edge_j.append(node1)

        hinges_floor = col_ph_per * floor_number
        for time_index in range(timestep):
            RigidZones[node1_name].face_dict["z_p"]["momentY"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof4"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["momentZ"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof5"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["axialX"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof3"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["shearY"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof1"][time_index]
            )
            RigidZones[node1_name].face_dict["z_p"]["shearZ"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof2"][time_index]
            )

            RigidZones[node1_name].face_dict["z_p"]["fc"] = fc
            RigidZones[node1_name].face_dict["z_p"]["b"] = b
            RigidZones[node1_name].face_dict["z_p"]["d"] = d
            RigidZones[node1_name].face_dict["z_p"]["length"] = member_length
            RigidZones[node1_name].face_dict["z_p"]["Mn"] = Mn
            RigidZones[node1_name].face_dict["z_p"]["Mn_neg"] = Mn_neg
            RigidZones[node1_name].face_dict["z_p"]["mom_B"] = mom_B
            RigidZones[node1_name].face_dict["z_p"]["mom_D"] = mom_D
            RigidZones[node1_name].face_dict["z_p"]["mom_E"] = mom_E
            RigidZones[node1_name].face_dict["z_p"]["rot_C"] = rot_C
            RigidZones[node1_name].face_dict["z_p"]["rot_D"] = rot_D

            RigidZones[node2_name].face_dict["z_n"]["momentY"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof4"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["momentZ"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof5"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["axialX"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof3"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["shearY"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof1"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["shearZ"][time_index] = float(
                outColForce_df[str(outer_col_tag) + "dof2"][time_index]
            )
            RigidZones[node2_name].face_dict["z_n"]["fc"] = fc
            RigidZones[node2_name].face_dict["z_n"]["b"] = b
            RigidZones[node2_name].face_dict["z_n"]["d"] = d
            RigidZones[node2_name].face_dict["z_n"]["length"] = member_length
            RigidZones[node2_name].face_dict["z_n"]["Mn"] = Mn
            RigidZones[node2_name].face_dict["z_n"]["Mn_neg"] = Mn_neg
            RigidZones[node2_name].face_dict["z_n"]["mom_B"] = mom_B
            RigidZones[node2_name].face_dict["z_n"]["mom_D"] = mom_D
            RigidZones[node2_name].face_dict["z_n"]["mom_E"] = mom_E
            RigidZones[node2_name].face_dict["z_n"]["rot_C"] = rot_C
            RigidZones[node2_name].face_dict["z_n"]["rot_D"] = rot_D

    # x beam
    for x_beam_name in x_beam_dict.keys():
        x_beam_tag = int(x_beam_dict[x_beam_name][6]) + 1
        x_beam_node1_tag = int(x_beam_dict[x_beam_name][7])
        x_beam_node2_tag = int(x_beam_dict[x_beam_name][8])
        floor_num = int(x_beam_name.split("_")[1])
        x1 = float(x_beam_dict[x_beam_name][0])
        y1 = float(x_beam_dict[x_beam_name][1])
        x2 = float(x_beam_dict[x_beam_name][3])
        y2 = float(x_beam_dict[x_beam_name][4])
        floor_name = str(floor_num) + "F"

        fc = fc_dict[floor_name]
        b = x_beam_size[floor_name][0]
        d = x_beam_size[floor_name][1]
        is_beam = 1
        is_column = 0
        is_lrb = 0
        is_nrb = 0
        is_vd = 0

        # exact (x, y) match only; the old code also accepted the transposed point (y, x) and the last
        # match won, giving members another member's hinge properties (see e2k_lookup.py)
        point1_name = int(e2k_lookup.find_point(points, x1, y1))
        point2_name = int(e2k_lookup.find_point(points, x2, y2))
        beam_name = e2k_lookup.find_beam_line(beam_lines, point1_name, point2_name)
        member_length = float(beam_lines[beam_name][2])

        specific_beam_name = floor_name + beam_name
        Mn = float(hinges_properties[specific_beam_name][1])
        Mn_neg = float(hinges_properties[specific_beam_name][2])
        mom_B = 1
        mom_C = 1
        mom_D = float(hinges_properties[specific_beam_name][5])
        mom_E = float(hinges_properties[specific_beam_name][5])
        rot_B = 0
        rot_C = float(hinges_properties[specific_beam_name][3])
        rot_D = float(hinges_properties[specific_beam_name][3])
        rot_E = float(hinges_properties[specific_beam_name][4])

        Qd = 0
        K2 = 0
        alpha_rb = 0

        Cd = 0
        alpha_vd = 0

        # edge_attr
        member_edge_attr = [
            member_length,
            is_beam,
            is_column,
            is_lrb,
            is_nrb,
            is_vd,
            fc,
            b,
            d,
            Mn,
            Mn_neg,
            mom_B,
            mom_D,
            mom_E,
            rot_C,
            rot_D,
            Qd,
            K2,
            alpha_rb,
            Cd,
            alpha_vd,
        ]

        edge_attr.append(member_edge_attr)
        edge_attr.append(member_edge_attr)

        # edge i, edge j
        node1, node2 = None, None
        for node in node_dict.keys():
            if node_dict[node][2] == x_beam_node1_tag:
                node1 = int(node_dict[node][0])
                node1_name = node
            if node_dict[node][2] == x_beam_node2_tag:
                node2 = int(node_dict[node][0])
                node2_name = node
        if node1 == None or node2 == None:
            raise ValueError(f"x beam {x_beam_name} node not found")

        edge_i.append(node1)
        edge_j.append(node2)
        edge_i.append(node2)
        edge_j.append(node1)

        # extract value from force file
        for time_index in range(timestep):
            RigidZones[node1_name].face_dict["x_p"]["momentY"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof4"][time_index]
            )
            RigidZones[node1_name].face_dict["x_p"]["momentZ"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof5"][time_index]
            )
            RigidZones[node1_name].face_dict["x_p"]["axialX"][time_index] = 0
            RigidZones[node1_name].face_dict["x_p"]["shearY"][time_index] = 0
            RigidZones[node1_name].face_dict["x_p"]["shearZ"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof3"][time_index]
            )
            RigidZones[node1_name].face_dict["x_p"]["fc"] = fc
            RigidZones[node1_name].face_dict["x_p"]["b"] = b
            RigidZones[node1_name].face_dict["x_p"]["d"] = d
            RigidZones[node1_name].face_dict["x_p"]["length"] = member_length
            RigidZones[node1_name].face_dict["x_p"]["Mn"] = Mn
            RigidZones[node1_name].face_dict["x_p"]["Mn_neg"] = Mn_neg
            RigidZones[node1_name].face_dict["x_p"]["mom_B"] = mom_B
            RigidZones[node1_name].face_dict["x_p"]["mom_D"] = mom_D
            RigidZones[node1_name].face_dict["x_p"]["mom_E"] = mom_E
            RigidZones[node1_name].face_dict["x_p"]["rot_C"] = rot_C
            RigidZones[node1_name].face_dict["x_p"]["rot_D"] = rot_D

            RigidZones[node2_name].face_dict["x_n"]["momentY"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof4"][time_index]
            )
            RigidZones[node2_name].face_dict["x_n"]["momentZ"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof5"][time_index]
            )
            RigidZones[node2_name].face_dict["x_n"]["axialX"][time_index] = 0
            RigidZones[node2_name].face_dict["x_n"]["shearY"][time_index] = 0
            RigidZones[node2_name].face_dict["x_n"]["shearZ"][time_index] = float(
                xBeamPHForce_df[str(x_beam_tag) + "dof3"][time_index]
            )
            RigidZones[node2_name].face_dict["x_n"]["fc"] = fc
            RigidZones[node2_name].face_dict["x_n"]["b"] = b
            RigidZones[node2_name].face_dict["x_n"]["d"] = d
            RigidZones[node2_name].face_dict["x_n"]["length"] = member_length
            RigidZones[node2_name].face_dict["x_n"]["Mn"] = Mn
            RigidZones[node2_name].face_dict["x_n"]["Mn_neg"] = Mn_neg
            RigidZones[node2_name].face_dict["x_n"]["mom_B"] = mom_B
            RigidZones[node2_name].face_dict["x_n"]["mom_D"] = mom_D
            RigidZones[node2_name].face_dict["x_n"]["mom_E"] = mom_E
            RigidZones[node2_name].face_dict["x_n"]["rot_C"] = rot_C
            RigidZones[node2_name].face_dict["x_n"]["rot_D"] = rot_D

    # y beam
    for y_beam_name in y_beam_dict.keys():
        y_beam_tag = int(y_beam_dict[y_beam_name][6]) + 1
        y_beam_node1_tag = int(y_beam_dict[y_beam_name][7])
        y_beam_node2_tag = int(y_beam_dict[y_beam_name][8])
        floor_num = int(y_beam_name.split("_")[1])
        x1 = float(y_beam_dict[y_beam_name][0])
        y1 = float(y_beam_dict[y_beam_name][1])
        x2 = float(y_beam_dict[y_beam_name][3])
        y2 = float(y_beam_dict[y_beam_name][4])
        floor_name = str(floor_num) + "F"

        fc = fc_dict[floor_name]
        b = y_beam_size[floor_name][0]
        d = y_beam_size[floor_name][1]
        is_beam = 1
        is_column = 0
        is_lrb = 0
        is_nrb = 0
        is_vd = 0

        # exact (x, y) match only; the old code also accepted the transposed point (y, x) and the last
        # match won, giving members another member's hinge properties (see e2k_lookup.py)
        point1_name = int(e2k_lookup.find_point(points, x1, y1))
        point2_name = int(e2k_lookup.find_point(points, x2, y2))
        beam_name = e2k_lookup.find_beam_line(beam_lines, point1_name, point2_name)
        member_length = float(beam_lines[beam_name][2])

        specific_beam_name = floor_name + beam_name
        Mn = float(hinges_properties[specific_beam_name][1])
        Mn_neg = float(hinges_properties[specific_beam_name][2])
        mom_B = 1
        mom_C = 1
        mom_D = float(hinges_properties[specific_beam_name][5])
        mom_E = float(hinges_properties[specific_beam_name][5])
        rot_B = 0
        rot_C = float(hinges_properties[specific_beam_name][3])
        rot_D = float(hinges_properties[specific_beam_name][3])
        rot_E = float(hinges_properties[specific_beam_name][4])

        Qd = 0
        K2 = 0
        alpha_rb = 0

        Cd = 0
        alpha_vd = 0

        member_edge_attr = [
            member_length,
            is_beam,
            is_column,
            is_lrb,
            is_nrb,
            is_vd,
            fc,
            b,
            d,
            Mn,
            Mn_neg,
            mom_B,
            mom_D,
            mom_E,
            rot_C,
            rot_D,
            Qd,
            K2,
            alpha_rb,
            Cd,
            alpha_vd,
        ]

        edge_attr.append(member_edge_attr)
        edge_attr.append(member_edge_attr)

        node1, node2 = None, None
        for node in node_dict.keys():
            if node_dict[node][2] == y_beam_node1_tag:
                node1 = int(node_dict[node][0])
                node1_name = node
            if node_dict[node][2] == y_beam_node2_tag:
                node2 = int(node_dict[node][0])
                node2_name = node
        if node1 == None or node2 == None:
            raise ValueError(f"y beam {y_beam_name} node not found")

        edge_i.append(node1)
        edge_j.append(node2)
        edge_i.append(node2)
        edge_j.append(node1)

        # extract value from force file
        for time_index in range(timestep):
            RigidZones[node1_name].face_dict["y_p"]["momentY"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof4"][time_index]
            )
            RigidZones[node1_name].face_dict["y_p"]["momentZ"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof5"][time_index]
            )
            RigidZones[node1_name].face_dict["y_p"]["axialX"][time_index] = 0
            RigidZones[node1_name].face_dict["y_p"]["shearY"][time_index] = 0
            RigidZones[node1_name].face_dict["y_p"]["shearZ"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof3"][time_index]
            )
            RigidZones[node1_name].face_dict["y_p"]["fc"] = fc
            RigidZones[node1_name].face_dict["y_p"]["b"] = b
            RigidZones[node1_name].face_dict["y_p"]["d"] = d
            RigidZones[node1_name].face_dict["y_p"]["length"] = member_length
            RigidZones[node1_name].face_dict["y_p"]["Mn"] = Mn
            RigidZones[node1_name].face_dict["y_p"]["Mn_neg"] = Mn_neg
            RigidZones[node1_name].face_dict["y_p"]["mom_B"] = mom_B
            RigidZones[node1_name].face_dict["y_p"]["mom_D"] = mom_D
            RigidZones[node1_name].face_dict["y_p"]["mom_E"] = mom_E
            RigidZones[node1_name].face_dict["y_p"]["rot_C"] = rot_C
            RigidZones[node1_name].face_dict["y_p"]["rot_D"] = rot_D

            RigidZones[node2_name].face_dict["y_n"]["momentY"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof4"][time_index]
            )
            RigidZones[node2_name].face_dict["y_n"]["momentZ"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof5"][time_index]
            )
            RigidZones[node2_name].face_dict["y_n"]["axialX"][time_index] = 0
            RigidZones[node2_name].face_dict["y_n"]["shearY"][time_index] = 0
            RigidZones[node2_name].face_dict["y_n"]["shearZ"][time_index] = float(
                yBeamPHForce_df[str(y_beam_tag) + "dof3"][time_index]
            )
            RigidZones[node2_name].face_dict["y_n"]["fc"] = fc
            RigidZones[node2_name].face_dict["y_n"]["b"] = b
            RigidZones[node2_name].face_dict["y_n"]["d"] = d
            RigidZones[node2_name].face_dict["y_n"]["length"] = member_length
            RigidZones[node2_name].face_dict["y_n"]["Mn"] = Mn
            RigidZones[node2_name].face_dict["y_n"]["Mn_neg"] = Mn_neg
            RigidZones[node2_name].face_dict["y_n"]["mom_B"] = mom_B
            RigidZones[node2_name].face_dict["y_n"]["mom_D"] = mom_D
            RigidZones[node2_name].face_dict["y_n"]["mom_E"] = mom_E
            RigidZones[node2_name].face_dict["y_n"]["rot_C"] = rot_C
            RigidZones[node2_name].face_dict["y_n"]["rot_D"] = rot_D

    edge_index = torch.tensor([edge_i, edge_j], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    # gm
    gm_folder = model_path + "/GroundMotion"
    for gm_name in os.listdir(gm_folder):
        if gm_name.endswith(".txt"):
            gm = gm_name.split(".")[0]
            if gm.split("_")[1] == "FN":
                gm_X_name = gm_name
                gm_X_list = read_gm_to_list(gm_folder + "/" + gm_X_name)
            elif gm.split("_")[1] == "FP":
                gm_Y_name = gm_name
                gm_Y_list = read_gm_to_list(gm_folder + "/" + gm_Y_name)

    gm_timestep = len(gm_X_list)

    # x, y
    # data.x: XYZ grid nums(3), node_grid(3), if_bottom(1), if_top(1), if_side(1), if_rb(1), if_vd(1),
    #         Ux_Uz_Ry(3*3), period(3), mass(1), section_info_per_face(16*6), ground_motion_x(time patch), ground_motion_z(time patch)
    # data.y: acc(2), vel(2), disp(2), momentY(6), momentZ(6), axialX(6), shearY(6), shearZ(6)
    # data.x_y_z_gird: grid_num(3)
    section_info_dim = 11
    x = torch.zeros((node_count, 7 + section_info_dim * 6))  # 35
    y = torch.zeros((node_count, timestep, 36))

    for node_name in node_dict.keys():
        node_count = int(node_dict[node_name][0])
        node_tag = node_dict[node_name][2]
        x_grid_num = node_dict[node_name][3]
        y_grid_num = node_dict[node_name][4]
        floor_num = node_dict[node_name][5]
        x_node = node_dict[node_name][6]
        y_node = node_dict[node_name][7]
        z_node = node_dict[node_name][8]
        eigen1 = node_dict[node_name][9]
        eigen2 = node_dict[node_name][10]
        eigen3 = node_dict[node_name][11]
        mass = node_dict[node_name][12]

        # x, y
        x[node_count, 0] = x_span_number
        x[node_count, 1] = y_span_number
        x[node_count, 2] = floor_number
        x[node_count, 3] = x_grid_num
        x[node_count, 4] = y_grid_num
        x[node_count, 5] = floor_num
        x[node_count, 6] = mass

        # Section information
        for i, face in enumerate(["x_n", "x_p", "y_n", "y_p", "z_n", "z_p"]):
            start_index = 7 + i * section_info_dim
            x[node_count, start_index] = RigidZones[node_name].face_dict[face]["fc"]
            x[node_count, start_index + 1] = RigidZones[node_name].face_dict[face]["b"]
            x[node_count, start_index + 2] = RigidZones[node_name].face_dict[face]["d"]
            x[node_count, start_index + 3] = RigidZones[node_name].face_dict[face][
                "length"
            ]
            x[node_count, start_index + 4] = RigidZones[node_name].face_dict[face]["Mn"]
            x[node_count, start_index + 5] = RigidZones[node_name].face_dict[face][
                "Mn_neg"
            ]
            x[node_count, start_index + 6] = RigidZones[node_name].face_dict[face][
                "mom_B"
            ]
            x[node_count, start_index + 7] = RigidZones[node_name].face_dict[face][
                "mom_D"
            ]
            x[node_count, start_index + 8] = RigidZones[node_name].face_dict[face][
                "mom_E"
            ]
            x[node_count, start_index + 9] = RigidZones[node_name].face_dict[face][
                "rot_C"
            ]
            x[node_count, start_index + 10] = RigidZones[node_name].face_dict[face][
                "rot_D"
            ]

        # y:
        # Acc, Vel, Disp
        if int([*str(node_tag)][-1]) == 9 or int([*str(node_tag)][-1]) == 8:
            y[node_count, :, 0:1] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )
            y[node_count, :, 1:2] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )
            y[node_count, :, 2:3] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )
            y[node_count, :, 3:4] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )
            y[node_count, :, 4:5] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )
            y[node_count, :, 5:6] = torch.FloatTensor(
                np.array([0 for i in range(timestep)]).reshape(-1, 1)
            )

        else:
            y[node_count, :, 0:1] = torch.FloatTensor(
                acc_df[str(node_tag) + "dof1"].values.reshape(-1, 1)
            )
            y[node_count, :, 1:2] = torch.FloatTensor(
                acc_df[str(node_tag) + "dof2"].values.reshape(-1, 1)
            )
            y[node_count, :, 2:3] = torch.FloatTensor(
                vel_df[str(node_tag) + "dof1"].values.reshape(-1, 1)
            )
            y[node_count, :, 3:4] = torch.FloatTensor(
                vel_df[str(node_tag) + "dof2"].values.reshape(-1, 1)
            )
            y[node_count, :, 4:5] = torch.FloatTensor(
                dis_df[str(node_tag) + "dof1"].values.reshape(-1, 1)
            )
            y[node_count, :, 5:6] = torch.FloatTensor(
                dis_df[str(node_tag) + "dof2"].values.reshape(-1, 1)
            )

        # Moment Y
        y[node_count, :, 6] = RigidZones[node_name].face_dict["x_n"]["momentY"]
        y[node_count, :, 7] = RigidZones[node_name].face_dict["x_p"]["momentY"]
        y[node_count, :, 8] = RigidZones[node_name].face_dict["y_n"]["momentY"]
        y[node_count, :, 9] = RigidZones[node_name].face_dict["y_p"]["momentY"]
        y[node_count, :, 10] = RigidZones[node_name].face_dict["z_n"]["momentY"]
        y[node_count, :, 11] = RigidZones[node_name].face_dict["z_p"]["momentY"]

        # Moment Z
        y[node_count, :, 12] = RigidZones[node_name].face_dict["x_n"]["momentZ"]
        y[node_count, :, 13] = RigidZones[node_name].face_dict["x_p"]["momentZ"]
        y[node_count, :, 14] = RigidZones[node_name].face_dict["y_n"]["momentZ"]
        y[node_count, :, 15] = RigidZones[node_name].face_dict["y_p"]["momentZ"]
        y[node_count, :, 16] = RigidZones[node_name].face_dict["z_n"]["momentZ"]
        y[node_count, :, 17] = RigidZones[node_name].face_dict["z_p"]["momentZ"]

        # AxialX
        y[node_count, :, 18] = RigidZones[node_name].face_dict["x_n"]["axialX"]
        y[node_count, :, 19] = RigidZones[node_name].face_dict["x_p"]["axialX"]
        y[node_count, :, 20] = RigidZones[node_name].face_dict["y_n"]["axialX"]
        y[node_count, :, 21] = RigidZones[node_name].face_dict["y_p"]["axialX"]
        y[node_count, :, 22] = RigidZones[node_name].face_dict["z_n"]["axialX"]
        y[node_count, :, 23] = RigidZones[node_name].face_dict["z_p"]["axialX"]

        # ShearY
        y[node_count, :, 24] = RigidZones[node_name].face_dict["x_n"]["shearY"]
        y[node_count, :, 25] = RigidZones[node_name].face_dict["x_p"]["shearY"]
        y[node_count, :, 26] = RigidZones[node_name].face_dict["y_n"]["shearY"]
        y[node_count, :, 27] = RigidZones[node_name].face_dict["y_p"]["shearY"]
        y[node_count, :, 28] = RigidZones[node_name].face_dict["z_n"]["shearY"]
        y[node_count, :, 29] = RigidZones[node_name].face_dict["z_p"]["shearY"]

        # ShearZ
        y[node_count, :, 30] = RigidZones[node_name].face_dict["x_n"]["shearZ"]
        y[node_count, :, 31] = RigidZones[node_name].face_dict["x_p"]["shearZ"]
        y[node_count, :, 32] = RigidZones[node_name].face_dict["y_n"]["shearZ"]
        y[node_count, :, 33] = RigidZones[node_name].face_dict["y_p"]["shearZ"]
        y[node_count, :, 34] = RigidZones[node_name].face_dict["z_n"]["shearZ"]
        y[node_count, :, 35] = RigidZones[node_name].face_dict["z_p"]["shearZ"]

        # Make above data into a torch_geometric.data.Data object
    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_attr=edge_attr,
        grid_num=grid_num,
        path=model_path,
        gm_X_name=gm_X_name,
        gm_Y_name=gm_Y_name,
    )

    torch.save(data, join(model_path, "structure_graph_NodeAsNode.pt"))


def gen(args):

    target_dir, structure_dir, new_target_dir, _, _, _ = args

    generate(args)
    transfer_to_other_folder(target_dir, structure_dir, new_target_dir)


def generate_graph_NodeAsNode(
    target_dir, new_target_dir, base_load_per_area, load_per_area, col_ph_per
):
    processes = 14
    print(f"Start generating graph, processes: {processes}......")

    p_pool = []

    for index, structure_dir in enumerate(sorted(os.listdir(target_dir))):
        structure_index = int(structure_dir.split(".")[0].replace("model", ""))
        # if structure_index < start_index:  continue
        if check_if_pt_file_already_exist(target_dir, structure_dir):
            # preserving
            # print(f'Graph for structure index: { structure_index} already exists...... ')
            # transfer_to_other_folder(target_dir, structure_dir, new_target_dir)
            # continue
            # --------------------------------------------------------
            # deleting
            delete_pt(target_dir, structure_dir)
            print(f"Generating graph for structure index: { structure_index}......")
            args = (
                target_dir,
                structure_dir,
                new_target_dir,
                base_load_per_area,
                load_per_area,
                col_ph_per,
            )
            p_pool.append(args)
        else:
            print(f"Generating graph for structure index: { structure_index}......")
            args = (
                target_dir,
                structure_dir,
                new_target_dir,
                base_load_per_area,
                load_per_area,
                col_ph_per,
            )
            p_pool.append(args)

    with Pool(processes=processes) as p:
        for i in p.imap_unordered(gen, p_pool):
            time.sleep(0.1)


def read_gm_to_list(filename):
    data_list = []
    with open(filename, "r") as file:
        for line in file:
            # Strip newline and any trailing whitespace characters
            data_item = float(line.strip())
            data_list.append(data_item)
    return data_list


def check_results_equal_timestep(results_df):
    results_df.drop(results_df.columns[0], axis=1, inplace=True)

    max_time = results_df["Time"].max()
    timestep = results_df["Time"].diff().max()
    if max_time % timestep == 0:
        timestep_num = int(max_time / timestep)
    else:
        timestep_num = ceil(max_time / timestep)

    time_indices = [
        float("{:.3f}".format(i * timestep)) for i in range(1, timestep_num)
    ]
    col_name = results_df.columns
    df = pd.DataFrame(columns=col_name)
    df["Time"] = time_indices

    index = 0
    for time in time_indices:

        if time in results_df["Time"].values:
            row_to_insert = results_df[results_df["Time"] == time]

            df.iloc[index] = row_to_insert.iloc[0]
        else:

            last_row = results_df[results_df["Time"] < time].iloc[-1]
            time_of_last_row = last_row["Time"]
            next_row = results_df[results_df["Time"] > time].iloc[0]

            time_of_next_row = next_row["Time"]
            for col in col_name:
                if col == "Time":
                    continue

                ratio = (time - time_of_last_row) / (
                    time_of_next_row - time_of_last_row
                )
                value_to_insert = (
                    last_row[col] + (next_row[col] - last_row[col]) * ratio
                )
                df.loc[index, col] = value_to_insert

        index += 1
        df = df.astype(float)
    return df


def check_if_pt_file_already_exist(target_dir, structure_dir):
    folder_name = join(target_dir, structure_dir)
    graph_name = "structure_graph_NodeAsNode.pt"

    if graph_name in os.listdir(folder_name):
        print(f"folder {folder_name} already has graph......")
        return True
    return False


def delete_pt(target_dir, structure_dir):
    folder_name = join(target_dir, structure_dir)
    graph_name = "structure_graph_NodeAsNode.pt"

    if graph_name in os.listdir(folder_name):
        print(f"folder {folder_name} already has graph and deleting it ......")
        file_path = join(folder_name, graph_name)
        os.remove(file_path)


def transfer_to_other_folder(target_dir, structure_dir, new_target_dir):

    folder_name = join(target_dir, structure_dir)
    graph_name = "structure_graph_NodeAsNode.pt"
    ground_motion_folder = "GroundMotion"
    e2k_file = "etabs_model.e2k"
    structure_folder = join(target_dir, structure_dir)
    structure_folder = join(structure_folder, "Structure")

    if graph_name in os.listdir(folder_name):
        print(
            f"folder {folder_name} already has graph and copying it to another folder......"
        )
        file_path = join(folder_name, graph_name)
        new_folder = join(new_target_dir, structure_dir)
        if not os.path.exists(new_folder):
            os.makedirs(new_folder)
        else:
            shutil.rmtree(new_folder)
            os.makedirs(new_folder)
        new_file_path = join(new_folder, graph_name)

        shutil.copy(file_path, new_file_path)
        shutil.copytree(
            join(folder_name, ground_motion_folder),
            join(new_folder, ground_motion_folder),
        )
        shutil.copy(join(folder_name, e2k_file), join(new_folder, e2k_file))


class RigidZone:
    def __init__(self, node_name, timestep):
        self.name = node_name
        self.face_dict = {}
        self.section_dim = 16

        # Each node, there are 6 faces: x_n, x_p, y_n, y_p, z_n, z_p.   p, n is for positive, negative.
        # In each face, there are moment, shear, plastic hinge.
        self.face_dict["x_n"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )
        self.face_dict["x_p"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )
        self.face_dict["y_n"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )
        self.face_dict["y_p"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )
        self.face_dict["z_n"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )
        self.face_dict["z_p"] = dict(
            {
                "momentY": torch.zeros(timestep),
                "momentZ": torch.zeros(timestep),
                "axialX": torch.zeros(timestep),
                "shearY": torch.zeros(timestep),
                "shearZ": torch.zeros(timestep),
                "plastic_hinge_My": torch.zeros(timestep),
                "plastic_hinge_Mz": torch.zeros(timestep),
                "fc": 0,
                "b": 0,
                "d": 0,
                "length": 0,
                "Mn": 0,
                "Mn_neg": 0,
                "mom_B": 0,
                "mom_D": 0,
                "mom_E": 0,
                "rot_C": 0,
                "rot_D": 0,
                "Qd": 0,
                "K2": 0,
                "alpha_rb": 0,
                "Cd": 0,
                "alpha_vd": 0,
            }
        )


if __name__ == "__main__":
    for target_dir in [
        "/path/to/raw_frames/full_dynamic",
        # "/path/to/raw_frames/full_dynamic_100DBE",
    ]:

        new_target_dir = target_dir.replace("raw_frames", "graphs")

        if not os.path.exists(new_target_dir):
            os.makedirs(new_target_dir)
        else:
            shutil.rmtree(new_target_dir)
            os.makedirs(new_target_dir)

        base_load_per_area = 0.1
        load_per_area = 0.1
        col_ph_per = 1 / 2

        generate_graph_NodeAsNode(
            target_dir, new_target_dir, base_load_per_area, load_per_area, col_ph_per
        )

# args = (target_dir, base_load_per_area, load_per_area, col_ph_per)
# generate(args)
