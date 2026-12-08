import openseespy.opensees as op
import os
import numpy as np
import pandas as pd
import generate_xlsx_e2k
import json
import design_space
import shutil
import generate_rb_damper
import time


def generate_OP(
    tar_dir,
    load_per_area,
    base_load_per_area,
    rb_yes_or_no: str,
    modal_or_not,
    dynamic_or_not,
    beam_hinge_fix=False,
):
    # beam_hinge_fix: see OP_elements (default False = original model)

    op.wipe()
    op.model("basic", "-ndm", 3, "-ndf", 6)

    # define all the writen files
    ph_node_file = tar_dir + "/Structure/ph_node.txt"
    master_node_file = tar_dir + "/Structure/m_node.txt"
    x_grid_file = tar_dir + "/Structure/x_grid.txt"
    y_grid_file = tar_dir + "/Structure/y_grid.txt"
    z_grid_file = tar_dir + "/Structure/z_grid.txt"
    e2k_file = tar_dir + "/etabs_model.e2k"
    inner_column_file = tar_dir + "/Structure/inner_column.txt"
    outer_column_file = tar_dir + "/Structure/outer_column.txt"
    inner_column_ph_file = tar_dir + "/Structure/inner_column_w_ph.txt"
    outer_column_ph_file = tar_dir + "/Structure/outer_column_w_ph.txt"
    x_beam_ph_file = tar_dir + "/Structure/x_beam_w_ph.txt"
    y_beam_ph_file = tar_dir + "/Structure/y_beam_w_ph.txt"
    floor_node_file = tar_dir + "/Structure/floor_node.txt"

    hinges_properties_file = tar_dir + "/Structure/hinges_properties.txt"

    out_column_size_file = tar_dir + "/Section/out_column_size.txt"
    inn_column_size_file = tar_dir + "/Section/inn_column_size.txt"
    out_column_r_ratio_file = tar_dir + "/Section/out_column_r_ratio.txt"
    inn_column_r_ratio_file = tar_dir + "/Section/inn_column_r_ratio.txt"
    x_beam_size_file = tar_dir + "/Section/x_beam_size.txt"
    y_beam_size_file = tar_dir + "/Section/y_beam_size.txt"
    x_beam_r_ratio_file = tar_dir + "/Section/x_beam_r_ratio.txt"
    y_beam_r_ratio_file = tar_dir + "/Section/y_beam_r_ratio.txt"
    fc_file = tar_dir + "/Section/fc.txt"

    tar_ground_motion_dir = tar_dir + "/GroundMotion"

    # create result folder
    result_dir = tar_dir + "/Results"
    if os.path.exists(result_dir) == False:
        os.mkdir(result_dir)

    modal_file = result_dir + "/ModalAnalysisReport.txt"

    total_mass = OP_nodes(
        ph_node_file,
        master_node_file,
        x_grid_file,
        y_grid_file,
        z_grid_file,
        x_beam_size_file,
        y_beam_size_file,
        out_column_size_file,
        inn_column_size_file,
        base_load_per_area,
        load_per_area,
    )

    OP_sections(
        out_column_size_file,
        inn_column_size_file,
        x_beam_size_file,
        y_beam_size_file,
        fc_file,
    )

    hinges_properties = OP_materials(hinges_properties_file)

    OP_elements(
        e2k_file,
        outer_column_file,
        inner_column_file,
        outer_column_ph_file,
        inner_column_ph_file,
        x_beam_ph_file,
        y_beam_ph_file,
        hinges_properties,
        beam_hinge_fix,
    )

    rigid_diaphragm(floor_node_file, master_node_file, z_grid_file)
    fix_base_wo_rb(ph_node_file)

    # assign time history
    # analysis
    if modal_or_not == "yes":

        modal_analysis(z_grid_file, modal_file, solver="-genBandArpack")

        rayleigh_damping(modal_file)

        if dynamic_or_not == "yes":
            if os.path.exists(tar_ground_motion_dir) == False:
                raise Exception("no groud motion assigned yet!")

            for file in os.listdir(tar_ground_motion_dir):
                filename = file.replace(".txt", "").split("_")
                if filename[1] == "FN":
                    ground_motion_x = tar_ground_motion_dir + "/" + file
                elif filename[1] == "FP":
                    ground_motion_y = tar_ground_motion_dir + "/" + file

            dt = 0.02
            total_duration = assign_ground_motion_bidir(
                ground_motion_x, ground_motion_y, dt
            )
            # total_duration = 0.02
            print(f"total duration {total_duration}")
            total_time_step = round(total_duration / dt)
            run_dynamic_analysis(
                total_duration,
                total_time_step,
                master_node_file,
                ph_node_file,
                inner_column_ph_file,
                inner_column_file,
                outer_column_ph_file,
                outer_column_file,
                x_beam_ph_file,
                y_beam_ph_file,
                result_dir,
            )

        elif dynamic_or_not == "no":
            return
        else:
            raise Exception('Please type "yes" or "no" for dynamic_or_not')

    elif modal_or_not == "no":
        return

    else:
        raise Exception('Please type "yes" or "no" for modal_or_not')


def generate_OP_no_PH(
    tar_dir, load_per_area, base_load_per_area, modal_or_not, dynamic_or_not
):

    op.wipe()
    op.model("basic", "-ndm", 3, "-ndf", 6)

    # define all the writen files
    ph_node_file = tar_dir + "/Structure/ph_node.txt"
    master_node_file = tar_dir + "/Structure/m_node.txt"
    x_grid_file = tar_dir + "/Structure/x_grid.txt"
    y_grid_file = tar_dir + "/Structure/y_grid.txt"
    z_grid_file = tar_dir + "/Structure/z_grid.txt"
    e2k_file = tar_dir + "/etabs_model.e2k"
    inner_column_file = tar_dir + "/Structure/inner_column.txt"
    outer_column_file = tar_dir + "/Structure/outer_column.txt"
    inner_column_ph_file = tar_dir + "/Structure/inner_column_w_ph.txt"
    outer_column_ph_file = tar_dir + "/Structure/outer_column_w_ph.txt"
    x_beam_ph_file = tar_dir + "/Structure/x_beam_w_ph.txt"
    y_beam_ph_file = tar_dir + "/Structure/y_beam_w_ph.txt"
    x_beam_file = tar_dir + "/Structure/x_beam.txt"
    y_beam_file = tar_dir + "/Structure/y_beam.txt"
    floor_node_file = tar_dir + "/Structure/floor_node.txt"

    out_column_size_file = tar_dir + "/Section/out_column_size.txt"
    inn_column_size_file = tar_dir + "/Section/inn_column_size.txt"
    out_column_r_ratio_file = tar_dir + "/Section/out_column_r_ratio.txt"
    inn_column_r_ratio_file = tar_dir + "/Section/inn_column_r_ratio.txt"
    x_beam_size_file = tar_dir + "/Section/x_beam_size.txt"
    y_beam_size_file = tar_dir + "/Section/y_beam_size.txt"
    x_beam_r_ratio_file = tar_dir + "/Section/x_beam_r_ratio.txt"
    y_beam_r_ratio_file = tar_dir + "/Section/y_beam_r_ratio.txt"
    fc_file = tar_dir + "/Section/fc.txt"

    tar_ground_motion_dir = tar_dir + "/GroundMotion"

    # create result folder
    result_dir = tar_dir + "/Results"
    if os.path.exists(result_dir) == False:
        os.mkdir(result_dir)

    modal_file = result_dir + "/ModalAnalysisReport.txt"

    ph_or_not = "no"

    total_mass = OP_nodes(
        ph_node_file,
        master_node_file,
        x_grid_file,
        y_grid_file,
        z_grid_file,
        x_beam_size_file,
        y_beam_size_file,
        out_column_size_file,
        inn_column_size_file,
        base_load_per_area,
        load_per_area,
        ph_or_not,
    )

    OP_sections(
        out_column_size_file,
        inn_column_size_file,
        x_beam_size_file,
        y_beam_size_file,
        fc_file,
    )

    # hinges_properties = OP_materials(hinges_properties_file)

    OP_elements_wo_ph(
        e2k_file, outer_column_file, inner_column_file, x_beam_file, y_beam_file
    )

    rigid_diaphragm(floor_node_file, master_node_file, z_grid_file, ph_or_not)
    fix_base_wo_rb(ph_node_file)

    # assign time history
    # analysis
    if modal_or_not == "yes":

        modal_analysis(z_grid_file, modal_file, solver="-genBandArpack")

        rayleigh_damping(modal_file)

        if dynamic_or_not == "yes":
            if os.path.exists(tar_ground_motion_dir) == False:
                raise Exception("no groud motion assigned yet!")

            for file in os.listdir(tar_ground_motion_dir):
                filename = file.replace(".txt", "").split("_")
                if filename[1] == "FN":
                    ground_motion_x = tar_ground_motion_dir + "/" + file
                elif filename[1] == "FP":
                    ground_motion_y = tar_ground_motion_dir + "/" + file

            dt = 0.02
            total_duration = assign_ground_motion_bidir(
                ground_motion_x, ground_motion_y, dt
            )
            total_duration = 0.02
            print(f"total duration {total_duration}")
            total_time_step = round(total_duration / dt)

            run_dynamic_analysis_no_PH(
                total_duration,
                total_time_step,
                master_node_file,
                ph_node_file,
                inner_column_ph_file,
                inner_column_file,
                outer_column_ph_file,
                outer_column_file,
                x_beam_ph_file,
                y_beam_ph_file,
                result_dir,
            )

        elif dynamic_or_not == "no":
            return
        else:
            raise Exception('Please type "yes" or "no" for dynamic_or_not')

    elif modal_or_not == "no":
        return

    else:
        raise Exception('Please type "yes" or "no" for modal_or_not')


def read_e2k(e2k_file: str):
    print(f"reading {e2k_file}")
    # check files exist
    if os.path.exists(e2k_file) == False:
        raise Exception("no such ETABS file!")

    # extract e2k file
    e2k = open(e2k_file, "r", encoding="utf-8", errors="ignore").readlines()
    x_grid = []
    y_grid = []
    points = {}
    beam_lines = {}
    column_lines = {}

    for line in e2k:
        contents = line.split()
        if len(contents) == 0:
            continue  # skip blank lines
        #   check if the units are kgf, cm, c
        if contents[0] == "UNITS":
            assert (
                contents[1] == '"KGF"'
                and contents[2] == '"CM"'
                and contents[3] == '"C"'
            ), "The e2k has wrong units. PLZ change it through etabs first!"
        # extract x grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"X"':
            x_grid_name = contents[3].replace('"', "")
            x_loc = float(contents[7])
            x_grid += [x_loc]
            x_grid.sort
        # extract y grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"Y"':
            y_grid_name = contents[3].replace('"', "")
            y_loc = float(contents[7])
            y_grid += [y_loc]
            y_grid.sort
        elif contents[0] == "POINT":
            point_name = contents[1].replace('"', "")
            x = contents[2]
            y = contents[3]
            points[point_name] = [x, y]

        elif contents[0] == "LINE":
            line_name = contents[1].replace('"', "")
            if contents[2] == "BEAM":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                beam_lines[line_name] = [point1, point2, length]
            elif contents[2] == "COLUMN":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                column_lines[line_name] = [point1, length]

    return x_grid, y_grid, points, beam_lines, column_lines


def OP_nodes(
    ph_node_file,
    master_node_file,
    x_grid_file,
    y_grid_file,
    z_grid_file,
    x_beam_size_file,
    y_beam_size_file,
    out_column_size_file,
    inn_column_size_file,
    base_load_per_area,
    load_per_area,
    ph_or_not="yes",
):

    # check files exist
    if os.path.exists(ph_node_file) == False:
        raise Exception("no such plastic hinges node file!")

    if os.path.exists(master_node_file) == False:
        raise Exception("no such master node file!")

    if os.path.exists(x_grid_file) == False:
        raise Exception("no such x grid file!")

    if os.path.exists(y_grid_file) == False:
        raise Exception("no such y grid file!")

    if os.path.exists(z_grid_file) == False:
        raise Exception("no such z grid file!")

    if os.path.exists(out_column_size_file) == False:
        raise Exception("no out_column_size file!")

    else:
        with open(out_column_size_file, newline="") as jsonfile:
            outer_column_size = json.load(jsonfile)

    if os.path.exists(inn_column_size_file) == False:
        raise Exception("no inn_column_size file!")
    else:
        with open(inn_column_size_file, newline="") as jsonfile:
            inner_column_size = json.load(jsonfile)

    if os.path.exists(x_beam_size_file) == False:
        raise Exception("no x_beam_size file!")
    else:
        with open(x_beam_size_file, newline="") as jsonfile:
            x_beam_size = json.load(jsonfile)

    if os.path.exists(y_beam_size_file) == False:
        raise Exception("no y_beam_size file!")
    else:
        with open(y_beam_size_file, newline="") as jsonfile:
            y_beam_size = json.load(jsonfile)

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

    # extract txt files into dictionary
    with open(ph_node_file, newline="") as jsonfile:
        node_dict = json.load(jsonfile)
    with open(master_node_file, newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)

    total_mass = 0

    for node in node_dict.keys():
        node_tag = int(node_dict[node][0])
        x = float(node_dict[node][1])
        y = float(node_dict[node][2])
        z = float(node_dict[node][3])
        floor = int(node.split("_")[1])
        x_num = int(node.split("_")[2])
        y_num = int(node.split("_")[3])
        node_last = node.split("_")[-1]

        story_name = str(floor) + "F"
        if ph_or_not == "yes":
            if node_last == "000":
                if floor == 1:
                    load = base_load_per_area
                else:
                    load = load_per_area
                x_grid = list(map(int, x_grid))
                y_grid = list(map(int, y_grid))
                z_grid = list(map(int, z_grid))

                # load 0 to not adding dead and live load to mass
                # load = 0

                # static mass or normal

                mass = (
                    generate_xlsx_e2k.tributary_area_load(
                        x_num,
                        y_num,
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

                # mass = 1.2* mass
                total_mass += mass
                op.node(node_tag, x, y, z, "-mass", *[mass, mass, 0, 0, 0, 0])

                # op.node(node_tag, x, y, z,'-mass', *[mass, mass, 0, 0, 0, 0])

            else:
                op.node(node_tag, x, y, z)

        elif ph_or_not == "no":
            if node_last == "000":
                if floor == 1:
                    load = base_load_per_area
                else:
                    load = load_per_area
                x_grid = list(map(int, x_grid))
                y_grid = list(map(int, y_grid))
                z_grid = list(map(int, z_grid))

                # load 0 to not adding dead and live load to mass
                # load = 0
                mass = (
                    generate_xlsx_e2k.tributary_area_load(
                        x_num,
                        y_num,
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

                # mass = 1.2* mass
                total_mass += mass
                op.node(node_tag, x, y, z, "-mass", *[mass, mass, 0, 0, 0, 0])

        else:
            raise Exception(
                'please give "yes" or "no" for ph_or_not in the OpenSees model'
            )

    for master_node in master_node_dict.keys():
        node_tag = int(master_node_dict[master_node][3])
        x = float(master_node_dict[master_node][0])
        y = float(master_node_dict[master_node][1])
        z = float(master_node_dict[master_node][2])
        op.node(node_tag, x, y, z)
    return total_mass


def OP_sections(
    out_column_size_file,
    inn_column_size_file,
    x_beam_size_file,
    y_beam_size_file,
    fc_file,
):
    # sections must be a dict {}
    # key: Floor number
    # value : [fc', column size h, column size b, column reinforcement ratio, beam size h, beam size b, beam reinforcement ratio]

    # extract file to dict
    if os.path.exists(out_column_size_file) == False:
        raise Exception("no out_column_size file!")

    else:
        with open(out_column_size_file, newline="") as jsonfile:
            out_column_size = json.load(jsonfile)

    if os.path.exists(inn_column_size_file) == False:
        raise Exception("no inn_column_size file!")

    else:
        with open(inn_column_size_file, newline="") as jsonfile:
            inn_column_size = json.load(jsonfile)

    if os.path.exists(x_beam_size_file) == False:
        raise Exception("no x_beam_size file!")

    else:
        with open(x_beam_size_file, newline="") as jsonfile:
            x_beam_size = json.load(jsonfile)

    if os.path.exists(y_beam_size_file) == False:
        raise Exception("no y_beam_size file!")

    else:
        with open(y_beam_size_file, newline="") as jsonfile:
            y_beam_size = json.load(jsonfile)

    if os.path.exists(fc_file) == False:
        raise Exception("no fc file!")

    else:
        with open(fc_file, newline="") as jsonfile:
            fc_dict = json.load(jsonfile)

    nu = 0.17
    # define Sections -------------------------------------------------------
    for floor_name in inn_column_size.keys():
        inn_column_tag = 1
        floor = floor_name.replace("F", "")
        section_tag = f"{inn_column_tag}{int(floor):02d}"

        b_column = float(inn_column_size[floor_name][0])
        d_column = float(inn_column_size[floor_name][1])
        area_column = d_column * b_column

        fc = int(fc_dict[floor_name])
        E_fc = 12000 * ((fc) ** (1 / 2))
        G_fc = E_fc / (2 * (1 + nu))

        # torsion constant J (rectangle) = beta*a*b^3
        # reduction factor 0.001
        a_column = max(d_column, b_column)
        b_column = min(d_column, b_column)
        beta_column = calculate_beta(a_column, b_column)
        J_column = beta_column * a_column * (b_column**3)
        J_column_mod = 0.001 * J_column

        # moment inertia Iy= 1/12*(b^3)*(a)
        Iy_column = 1 / 12 * (b_column**3) * (a_column)
        Iy_column_mod = 0.7 * Iy_column
        # moment inertia Iz= 1/12*(a^3)*(b)
        Iz_column = 1 / 12 * (a_column**3) * (b_column)
        Iz_column_mod = 0.7 * Iz_column

        # write op
        # section('Elastic', secTag, E_mod, A, Iz, Iy, G_mod, Jxx, alphaY=None, alphaZ=None)
        op.section(
            "Elastic",
            int(section_tag),
            E_fc,
            area_column,
            Iz_column_mod,
            Iy_column_mod,
            G_fc,
            J_column_mod,
        )

    for floor_name in out_column_size.keys():
        out_column_tag = 2
        floor = floor_name.replace("F", "")
        section_tag = f"{out_column_tag}{int(floor):02d}"

        b_column = float(out_column_size[floor_name][0])
        d_column = float(out_column_size[floor_name][1])
        area_column = d_column * b_column

        fc = int(fc_dict[floor_name])
        E_fc = 12000 * ((fc) ** (1 / 2))
        G_fc = E_fc / (2 * (1 + nu))

        # torsion constant J (rectangle) = beta*a*b^3
        # reduction factor 0.001
        a_column = max(d_column, b_column)
        b_column = min(d_column, b_column)
        beta_column = calculate_beta(a_column, b_column)
        J_column = beta_column * a_column * (b_column**3)
        J_column_mod = 0.001 * J_column

        # moment inertia Iy= 1/12*(b^3)*(a)
        Iy_column = 1 / 12 * (b_column**3) * (a_column)
        Iy_column_mod = 0.7 * Iy_column
        # moment inertia Iz= 1/12*(a^3)*(b)
        Iz_column = 1 / 12 * (a_column**3) * (b_column)
        Iz_column_mod = 0.7 * Iz_column

        # write op
        # section('Elastic', secTag, E_mod, A, Iz, Iy, G_mod, Jxx, alphaY=None, alphaZ=None)
        op.section(
            "Elastic",
            int(section_tag),
            E_fc,
            area_column,
            Iz_column_mod,
            Iy_column_mod,
            G_fc,
            J_column_mod,
        )

    for floor_name in x_beam_size.keys():
        x_beam_tag = 3
        floor = floor_name.replace("F", "")
        section_tag = f"{x_beam_tag}{int(floor):02d}"

        b_beam = float(x_beam_size[floor_name][0])
        d_beam = float(x_beam_size[floor_name][1])
        area_beam = b_beam * d_beam

        fc = int(fc_dict[floor_name])
        E_fc = 12000 * ((fc) ** (1 / 2))
        G_fc = E_fc / (2 * (1 + nu))

        # torsion constant J (rectangle) = beta*a*b^3
        # reduction factor 0.001
        a_beam = max(d_beam, b_beam)
        b_beam = min(d_beam, b_beam)
        beta_beam = calculate_beta(a_beam, b_beam)
        J_beam = beta_beam * a_beam * (b_beam**3)
        J_beam_mod = 0.001 * J_beam

        # moment inertia Iy= 1/12*(b^3)*(a)
        Iy_beam = 1 / 12 * (b_beam**3) * (a_beam)
        Iy_beam_mod = 0.7 * Iy_beam
        # moment inertia Iz= 1/12*(a^3)*(b)
        Iz_beam = 1 / 12 * (a_beam**3) * (b_beam)
        Iz_beam_mod = 0.7 * Iz_beam

        # write op
        # section('Elastic', secTag, E_mod, A, Iz, Iy, G_mod, Jxx, alphaY=None, alphaZ=None)
        op.section(
            "Elastic",
            int(section_tag),
            E_fc,
            area_beam,
            Iz_beam_mod,
            Iy_beam_mod,
            G_fc,
            J_beam_mod,
        )

    for floor_name in y_beam_size.keys():
        y_beam_tag = 4
        floor = floor_name.replace("F", "")
        section_tag = f"{y_beam_tag}{int(floor):02d}"

        b_beam = float(y_beam_size[floor_name][0])
        d_beam = float(y_beam_size[floor_name][1])
        area_beam = b_beam * d_beam

        fc = int(fc_dict[floor_name])
        E_fc = 12000 * ((fc) ** (1 / 2))
        G_fc = E_fc / (2 * (1 + nu))

        # torsion constant J (rectangle) = beta*a*b^3
        # reduction factor 0.001
        a_beam = max(d_beam, b_beam)
        b_beam = min(d_beam, b_beam)
        beta_beam = calculate_beta(a_beam, b_beam)
        J_beam = beta_beam * a_beam * (b_beam**3)
        J_beam_mod = 0.001 * J_beam

        # moment inertia Iy= 1/12*(b^3)*(a)
        Iy_beam = 1 / 12 * (b_beam**3) * (a_beam)
        Iy_beam_mod = 0.7 * Iy_beam
        # moment inertia Iz= 1/12*(a^3)*(b)
        Iz_beam = 1 / 12 * (a_beam**3) * (b_beam)
        Iz_beam_mod = 0.7 * Iz_beam

        # write op
        # section('Elastic', secTag, E_mod, A, Iz, Iy, G_mod, Jxx, alphaY=None, alphaZ=None)
        op.section(
            "Elastic",
            int(section_tag),
            E_fc,
            area_beam,
            Iz_beam_mod,
            Iy_beam_mod,
            G_fc,
            J_beam_mod,
        )


def OP_materials(hinges_properties_file):
    E_elastic = 10**13

    hinges_properties = {}

    if os.path.exists(hinges_properties_file) == False:
        raise Exception("no hinges properties file!")

    else:
        with open(hinges_properties_file, newline="") as jsonfile:
            hinges_properties = json.load(jsonfile)

    # start defining Materials -------------------------------------------------------
    # write rigid uniaxial material
    # uniaxialMaterial('Elastic', matTag, E, eta=0.0, Eneg=E)
    op.uniaxialMaterial("Elastic", 1, E_elastic)
    op.uniaxialMaterial("Elastic", 2, 0)
    # write all Plastic Hinges from TEASDA and ETABS
    max_tag = 0
    for hinge_name in hinges_properties.keys():
        properties = hinges_properties[hinge_name][:]
        length_of_prop = len(properties)
        assert length_of_prop == 6, f"{hinge_name} has wrong properties! "

        PH_tag = properties[0]
        if max_tag < int(PH_tag):
            max_tag = int(PH_tag)

        hinge_name_list = list(hinge_name)

        # beam
        if "B" in hinge_name_list:
            Mn_pos = properties[1]
            Mn_neg = properties[2]
            a_beam = properties[3]
            b_beam = properties[4]
            c_beam = properties[5]

            Moment_B_pos = Mn_pos * 1
            Moment_B_neg = Mn_neg * 1
            Moment_C_pos = Mn_pos * 1
            Moment_C_neg = Mn_neg * 1
            Moment_E_pos = Mn_pos * c_beam
            Moment_E_neg = Mn_neg * c_beam
            Curv_B_pos = 1 * 0
            Curv_B_neg = 1 * 0
            Curv_C_pos = 1 * a_beam
            Curv_C_neg = 1 * a_beam
            Curv_E_pos = 1 * b_beam
            Curv_E_neg = 1 * b_beam

        elif "C" in hinge_name_list:
            Mn = properties[1]
            My = properties[2]
            c_column = properties[3]
            d_column = properties[4]
            e_column = properties[5]

            Moment_B_pos = My
            Moment_B_neg = My
            Moment_C_pos = Mn * 1
            Moment_C_neg = Mn * 1
            Moment_E_pos = 0
            Moment_E_neg = 0
            Curv_B_pos = 1 * 0
            Curv_B_neg = 1 * 0
            Curv_C_pos = 1 * c_column
            Curv_C_neg = 1 * c_column
            Curv_E_pos = 1 * e_column
            Curv_E_neg = 1 * e_column

        as_Plus = (
            1 / E_elastic * (Moment_C_pos - Moment_B_pos) / (Curv_C_pos - Curv_B_pos)
        )
        as_Neg = (
            1 / E_elastic * (Moment_C_neg - Moment_B_neg) / (Curv_C_neg - Curv_B_neg)
        )
        My_Plus = Moment_B_pos
        My_Neg = -1 * Moment_B_neg
        Lamda = 1000
        c = 1
        theta_p_Plus = Curv_C_pos - Curv_B_pos
        theta_p_Neg = Curv_C_neg - Curv_B_neg
        theta_pc_Plus = Curv_E_pos - Curv_C_pos
        theta_pc_Neg = Curv_E_neg - Curv_C_neg
        if Moment_B_pos == 0 or Moment_E_pos == 0:
            Res_Pos = 10 ** (-5)
        else:
            Res_Pos = Moment_E_pos / Moment_B_pos

        if Moment_B_neg == 0 or Moment_E_neg == 0:
            Res_Neg = 10 ** (-5)
        else:
            Res_Neg = Moment_E_neg / Moment_B_neg
        theta_u_Plus = Curv_E_pos
        theta_u_Neg = Curv_E_neg
        d = 1
        # uniaxialMaterial('ModIMKPeakOriented', matTag, K0, as_Plus, as_Neg, My_Plus, My_Neg, Lamda_S, Lamda_C, Lamda_A, Lamda_K, c_S, c_C, c_A, c_K, theta_p_Plus, theta_p_Neg, theta_pc_Plus, theta_pc_Neg, Res_Pos, Res_Neg, theta_u_Plus, theta_u_Neg, D_Plus, D_Neg)
        op.uniaxialMaterial(
            "ModIMKPeakOriented",
            int(PH_tag),
            E_elastic,
            as_Plus,
            as_Neg,
            My_Plus,
            My_Neg,
            Lamda,
            Lamda,
            Lamda,
            Lamda,
            c,
            c,
            c,
            c,
            theta_p_Plus,
            theta_p_Neg,
            theta_pc_Plus,
            theta_pc_Neg,
            Res_Pos,
            Res_Neg,
            theta_u_Plus,
            theta_u_Neg,
            d,
            d,
        )

    return hinges_properties


def OP_elements(
    e2k_file: str,
    outer_column_file: str,
    inner_column_file: str,
    outer_column_ph_file: str,
    inner_column_ph_file: str,
    x_beam_ph_file: str,
    y_beam_ph_file: str,
    hinges_properties: dict,
    beam_hinge_fix=False,
):
    """beam_hinge_fix=False (default, original): the beam ModIMK material is on zeroLength dir 6.
    With the beam -orient vectors (x beam: x=[1,0,0], y=[0,1,0]; y beam: x=[0,-1,0], y=[1,0,0])
    local z is global Z for both, so dir 6 is rotation about the vertical axis (in the rigid
    diaphragm plane) and the beam hinges never act in bending.
    beam_hinge_fix=True: the material goes on dir 5 (rotation about local y = global Y for x
    beams, global X for y beams = strong-axis / vertical-plane bending), rigid material on the
    other dirs. The x-beam local y is flipped to [0,-1,0] so that for both beam directions a
    sagging (bottom-tension) hinge moment is positive (-> Mn_pos) and hogging negative (-> Mn_neg),
    as in calculate_PH (Mn_pos: bottom bars in tension)."""
    if beam_hinge_fix:
        beam_mats = [1, 1, 1, 1, "M3", 1]
        x_beam_orient = [1, 0, 0, 0, -1, 0]
    else:
        beam_mats = [1, 1, 1, 1, 1, "M3"]
        x_beam_orient = [1, 0, 0, 0, 1, 0]
    y_beam_orient = [0, -1, 0, 1, 0, 0]
    # geometric transformation
    IDColTransf = 1
    IDBeamXTransf = 2
    IDBeamYTransf = 3
    op.geomTransf("PDelta", int(IDColTransf), *[1, 0, 0])
    op.geomTransf("Linear", int(IDBeamXTransf), *[0, 0, 1])
    op.geomTransf("Linear", int(IDBeamYTransf), *[0, 0, 1])

    # read e2k file
    if os.path.exists(e2k_file) == False:
        raise Exception("no such ETABS file!")

    if os.path.exists(inner_column_file) == False:
        raise Exception("no such inner column file!")

    if os.path.exists(outer_column_file) == False:
        raise Exception("no such outer column file!")

    if os.path.exists(inner_column_ph_file) == False:
        raise Exception("no such inner column with plastic hinges file!")

    if os.path.exists(outer_column_ph_file) == False:
        raise Exception("no such outer column with plastic hinges file!")

    if os.path.exists(x_beam_ph_file) == False:
        raise Exception("no such x beam with plastic hinges file!")

    if os.path.exists(y_beam_ph_file) == False:
        raise Exception("no such y beam with plastic hinges file!")

    with open(inner_column_file, newline="") as jsonfile:
        inner_column_dict = json.load(jsonfile)
    with open(inner_column_ph_file, newline="") as jsonfile:
        inner_column_ph_dict = json.load(jsonfile)
    with open(outer_column_file, newline="") as jsonfile:
        outer_column_dict = json.load(jsonfile)
    with open(outer_column_ph_file, newline="") as jsonfile:
        outer_column_ph_dict = json.load(jsonfile)
    with open(x_beam_ph_file, newline="") as jsonfile:
        x_beam_ph_dict = json.load(jsonfile)
    with open(y_beam_ph_file, newline="") as jsonfile:
        y_beam_ph_dict = json.load(jsonfile)

    e2k = open(e2k_file, "r", encoding="utf-8", errors="ignore").readlines()
    x_grid = []
    y_grid = []
    points = {}
    beam_lines = {}
    column_lines = {}
    beam_assigns = []
    column_assigns = []
    for line in e2k:
        contents = line.split()
        if len(contents) == 0:
            continue  # skip blank lines
        #   check if the units are kgf, cm, c
        if contents[0] == "UNITS":
            assert (
                contents[1] == '"KGF"'
                and contents[2] == '"CM"'
                and contents[3] == '"C"'
            ), "The e2k has wrong units. PLZ change it through etabs first!"
        # extract x grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"X"':
            x_grid_name = contents[3].replace('"', "")
            x_loc = float(contents[7])
            x_grid += [x_loc]
            x_grid.sort
        # extract y grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"Y"':
            y_grid_name = contents[3].replace('"', "")
            y_loc = float(contents[7])
            y_grid += [y_loc]
            y_grid.sort
        elif contents[0] == "POINT":
            point_name = contents[1].replace('"', "")
            x = contents[2]
            y = contents[3]
            points[point_name] = [x, y]

        elif contents[0] == "LINE":
            line_name = contents[1].replace('"', "")
            if contents[2] == "BEAM":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                beam_lines[line_name] = [point1, point2]
            elif contents[2] == "COLUMN":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                column_lines[line_name] = point1

    # inner column with plastic hinges
    col_op_assigned = []
    for column_name in inner_column_ph_dict.keys():
        column_tag = int(inner_column_ph_dict[column_name][0])
        first_node = int(inner_column_ph_dict[column_name][1])
        second_node = int(inner_column_ph_dict[column_name][2])

        num = column_name.split("_")[-1]
        floor = int(column_name.split("_")[1])
        x = float(x_grid[int(column_name.split("_")[2])])
        y = float(y_grid[int(column_name.split("_")[3])])

        # section_tag = section_floor[floor][0]
        section_tag = f"1{floor:02d}"

        if int(num) in [1, 3]:
            for point_name in points.keys():
                if (
                    float(points[point_name][0]) == x
                    and float(points[point_name][1]) == y
                ):
                    for col_name in column_lines.keys():
                        if column_lines[col_name] == point_name:
                            col = col_name
                            hinge_name = f"{floor}F{col}"
                            hinge_tag = int(hinges_properties[hinge_name][0])
                            op.element(
                                "zeroLength",
                                int(column_tag),
                                *[int(first_node), int(second_node)],
                                "-mat",
                                *[1, 1, 1, 1, hinge_tag, hinge_tag],
                                "-dir ",
                                *[1, 2, 3, 4, 5, 6],
                                "-orient",
                                *[0, 0, 1],
                                *[0, -1, 0],
                            )
        elif int(num) in [2]:
            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )
    # inner column without plastic hinges
    for column_name in inner_column_dict.keys():
        if column_name not in col_op_assigned:
            column_tag = int(inner_column_dict[column_name][6])
            first_node = int(inner_column_dict[column_name][7])
            second_node = int(inner_column_dict[column_name][8])

            floor = int(column_name.split("_")[1])
            x = float(x_grid[int(column_name.split("_")[2])])
            y = float(y_grid[int(column_name.split("_")[3])])

            #  section_tag = section_floor[floor][0]
            section_tag = f"1{floor:02d}"

            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )

    # outer column with plastic hinges
    for column_name in outer_column_ph_dict.keys():
        column_tag = int(outer_column_ph_dict[column_name][0])
        first_node = int(outer_column_ph_dict[column_name][1])
        second_node = int(outer_column_ph_dict[column_name][2])

        num = column_name.split("_")[-1]
        floor = int(column_name.split("_")[1])
        x = float(x_grid[int(column_name.split("_")[2])])
        y = float(y_grid[int(column_name.split("_")[3])])

        #  section_tag = section_floor[floor][0]
        section_tag = f"2{floor:02d}"

        if int(num) in [1, 3]:
            for point_name in points.keys():
                if (
                    float(points[point_name][0]) == x
                    and float(points[point_name][1]) == y
                ):
                    for col_name in column_lines.keys():
                        if column_lines[col_name] == point_name:
                            col = col_name
                            hinge_name = f"{floor}F{col}"
                            hinge_tag = int(hinges_properties[hinge_name][0])
                            op.element(
                                "zeroLength",
                                int(column_tag),
                                *[int(first_node), int(second_node)],
                                "-mat",
                                *[1, 1, 1, 1, hinge_tag, hinge_tag],
                                "-dir ",
                                *[1, 2, 3, 4, 5, 6],
                                "-orient",
                                *[0, 0, 1],
                                *[0, -1, 0],
                            )
        elif int(num) in [2]:
            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )
    # outer column without plastic hinges
    for column_name in outer_column_dict.keys():
        if column_name not in col_op_assigned:
            column_tag = int(outer_column_dict[column_name][6])
            first_node = int(outer_column_dict[column_name][7])
            second_node = int(outer_column_dict[column_name][8])

            floor = int(column_name.split("_")[1])
            x = float(x_grid[int(column_name.split("_")[2])])
            y = float(y_grid[int(column_name.split("_")[3])])

            #  section_tag = section_floor[floor][0]
            section_tag = f"2{floor:02d}"

            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )

    # x beam
    for x_beam_name in x_beam_ph_dict.keys():
        x_beam_tag = int(x_beam_ph_dict[x_beam_name][0])
        first_node = int(x_beam_ph_dict[x_beam_name][1])
        second_node = int(x_beam_ph_dict[x_beam_name][2])

        num = x_beam_name.split("_")[-1]
        floor = int(x_beam_name.split("_")[1])
        x1 = float(x_grid[int(x_beam_name.split("_")[2])])
        y1 = float(y_grid[int(x_beam_name.split("_")[3])])
        x2 = float(x_grid[int(x_beam_name.split("_")[4])])
        y2 = float(y_grid[int(x_beam_name.split("_")[5])])
        # section_tag = section_floor[floor][0]
        section_tag = f"3{floor:02d}"

        if int(num) in [1, 3]:
            for point_name in points.keys():
                if (
                    float(points[point_name][0]) == x1
                    and float(points[point_name][1]) == y1
                ):
                    point1_name = point_name
                if (
                    float(points[point_name][0]) == x2
                    and float(points[point_name][1]) == y2
                ):
                    point2_name = point_name

            for xb_name in beam_lines.keys():
                if (
                    beam_lines[xb_name][0] == point1_name
                    and beam_lines[xb_name][1] == point2_name
                ) or (
                    beam_lines[xb_name][1] == point1_name
                    and beam_lines[xb_name][0] == point2_name
                ):
                    beam = xb_name
                    # M2_hinge_name = f'{floor}F{beam}-M2'
                    M3_hinge_name = f"{floor}F{beam}"
                    # M2_tag = int(hinges_properties[M2_hinge_name][0][1])
                    M3_tag = int(hinges_properties[M3_hinge_name][0])
                    op.element(
                        "zeroLength",
                        int(x_beam_tag),
                        *[int(first_node), int(second_node)],
                        "-mat",
                        *[M3_tag if m == "M3" else m for m in beam_mats],
                        "-dir ",
                        *[1, 2, 3, 4, 5, 6],
                        "-orient",
                        *x_beam_orient,
                    )
        elif int(num) in [2]:
            op.element(
                "elasticBeamColumn",
                int(x_beam_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDBeamXTransf),
            )

    # y beam
    for y_beam_name in y_beam_ph_dict.keys():
        y_beam_tag = int(y_beam_ph_dict[y_beam_name][0])
        first_node = int(y_beam_ph_dict[y_beam_name][1])
        second_node = int(y_beam_ph_dict[y_beam_name][2])

        num = y_beam_name.split("_")[-1]
        floor = int(y_beam_name.split("_")[1])
        x1 = float(x_grid[int(y_beam_name.split("_")[2])])
        y1 = float(y_grid[int(y_beam_name.split("_")[3])])
        x2 = float(x_grid[int(y_beam_name.split("_")[4])])
        y2 = float(y_grid[int(y_beam_name.split("_")[5])])
        # section_tag = section_floor[floor][0]
        section_tag = f"4{floor:02d}"

        if int(num) in [1, 3]:
            for point_name in points.keys():
                if (
                    float(points[point_name][0]) == x1
                    and float(points[point_name][1]) == y1
                ):
                    point1_name = point_name
                if (
                    float(points[point_name][0]) == x2
                    and float(points[point_name][1]) == y2
                ):
                    point2_name = point_name

            for yb_name in beam_lines.keys():
                if (
                    beam_lines[yb_name][0] == point1_name
                    and beam_lines[yb_name][1] == point2_name
                ) or (
                    beam_lines[yb_name][1] == point1_name
                    and beam_lines[yb_name][0] == point2_name
                ):
                    beam = yb_name
                    # M2_hinge_name = f'{floor}F{beam}-M2'
                    M3_hinge_name = f"{floor}F{beam}"
                    # M2_tag = int(hinges_properties[M2_hinge_name][0][1])
                    M3_tag = int(hinges_properties[M3_hinge_name][0])
                    op.element(
                        "zeroLength",
                        int(y_beam_tag),
                        *[int(first_node), int(second_node)],
                        "-mat",
                        *[M3_tag if m == "M3" else m for m in beam_mats],
                        "-dir ",
                        *[1, 2, 3, 4, 5, 6],
                        "-orient",
                        *y_beam_orient,
                    )
        elif int(num) in [2]:
            op.element(
                "elasticBeamColumn",
                int(y_beam_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDBeamYTransf),
            )


def OP_elements_wo_ph(
    e2k_file: str,
    outer_column_file: str,
    inner_column_file: str,
    x_beam_file: str,
    y_beam_file: str,
):
    # geometric transformation
    IDColTransf = 1
    IDBeamXTransf = 2
    IDBeamYTransf = 3
    op.geomTransf("PDelta", int(IDColTransf), *[1, 0, 0])
    op.geomTransf("Linear", int(IDBeamXTransf), *[0, 0, 1])
    op.geomTransf("Linear", int(IDBeamYTransf), *[0, 0, 1])

    # read e2k file
    if os.path.exists(e2k_file) == False:
        raise Exception("no such ETABS file!")

    if os.path.exists(inner_column_file) == False:
        raise Exception("no such inner column file!")

    if os.path.exists(outer_column_file) == False:
        raise Exception("no such outer column file!")

    if os.path.exists(x_beam_file) == False:
        raise Exception("no such x beam file!")

    if os.path.exists(y_beam_file) == False:
        raise Exception("no such y beam file!")

    with open(inner_column_file, newline="") as jsonfile:
        inner_column_dict = json.load(jsonfile)

    with open(outer_column_file, newline="") as jsonfile:
        outer_column_dict = json.load(jsonfile)

    with open(x_beam_file, newline="") as jsonfile:
        x_beam_dict = json.load(jsonfile)

    with open(y_beam_file, newline="") as jsonfile:
        y_beam_dict = json.load(jsonfile)

    e2k = open(e2k_file, "r", encoding="utf-8", errors="ignore").readlines()
    x_grid = []
    y_grid = []
    points = {}
    beam_lines = {}
    column_lines = {}
    beam_assigns = []
    column_assigns = []
    for line in e2k:
        contents = line.split()
        if len(contents) == 0:
            continue  # skip blank lines
        #   check if the units are kgf, cm, c
        if contents[0] == "UNITS":
            assert (
                contents[1] == '"KGF"'
                and contents[2] == '"CM"'
                and contents[3] == '"C"'
            ), "The e2k has wrong units. PLZ change it through etabs first!"
        # extract x grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"X"':
            x_grid_name = contents[3].replace('"', "")
            x_loc = float(contents[7])
            x_grid += [x_loc]
            x_grid.sort
        # extract y grid data for regular moment frame
        elif contents[0] == "GRID" and contents[5] == '"Y"':
            y_grid_name = contents[3].replace('"', "")
            y_loc = float(contents[7])
            y_grid += [y_loc]
            y_grid.sort
        elif contents[0] == "POINT":
            point_name = contents[1].replace('"', "")
            x = contents[2]
            y = contents[3]
            points[point_name] = [x, y]

        elif contents[0] == "LINE":
            line_name = contents[1].replace('"', "")
            if contents[2] == "BEAM":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                beam_lines[line_name] = [point1, point2]
            elif contents[2] == "COLUMN":
                point1 = contents[3].replace('"', "")
                point2 = contents[4].replace('"', "")
                x1 = float(points[point1][0])
                x2 = float(points[point2][0])
                y1 = float(points[point1][1])
                y2 = float(points[point2][1])
                length = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** (1 / 2)
                column_lines[line_name] = point1

    col_op_assigned = []
    # inner column without plastic hinges
    for column_name in inner_column_dict.keys():
        if column_name not in col_op_assigned:
            column_tag = int(inner_column_dict[column_name][6])
            first_node = int(inner_column_dict[column_name][7])
            second_node = int(inner_column_dict[column_name][8])

            floor = int(column_name.split("_")[1])
            x = float(x_grid[int(column_name.split("_")[2])])
            y = float(y_grid[int(column_name.split("_")[3])])

            #  section_tag = section_floor[floor][0]
            section_tag = f"1{floor:02d}"

            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )

    # outer column without plastic hinges
    for column_name in outer_column_dict.keys():
        if column_name not in col_op_assigned:
            column_tag = int(outer_column_dict[column_name][6])
            first_node = int(outer_column_dict[column_name][7])
            second_node = int(outer_column_dict[column_name][8])

            floor = int(column_name.split("_")[1])
            x = float(x_grid[int(column_name.split("_")[2])])
            y = float(y_grid[int(column_name.split("_")[3])])

            #  section_tag = section_floor[floor][0]
            section_tag = f"2{floor:02d}"

            col_name_wo_num = (
                column_name.split("_")[0]
                + "_"
                + column_name.split("_")[1]
                + "_"
                + column_name.split("_")[2]
                + "_"
                + column_name.split("_")[3]
            )
            col_op_assigned += [col_name_wo_num]
            op.element(
                "elasticBeamColumn",
                int(column_tag),
                *[int(first_node), int(second_node)],
                int(section_tag),
                int(IDColTransf),
            )

    # x beam
    for x_beam_name in x_beam_dict.keys():
        x_beam_tag = int(x_beam_dict[x_beam_name][6])
        first_node = int(x_beam_dict[x_beam_name][7])
        second_node = int(x_beam_dict[x_beam_name][8])

        num = x_beam_name.split("_")[-1]
        floor = int(x_beam_name.split("_")[1])
        x1 = float(x_grid[int(x_beam_name.split("_")[2])])
        y1 = float(y_grid[int(x_beam_name.split("_")[3])])
        x2 = float(x_grid[int(x_beam_name.split("_")[4])])
        y2 = float(y_grid[int(x_beam_name.split("_")[5])])
        # section_tag = section_floor[floor][0]
        section_tag = f"3{floor:02d}"

        op.element(
            "elasticBeamColumn",
            int(x_beam_tag),
            *[int(first_node), int(second_node)],
            int(section_tag),
            int(IDBeamXTransf),
        )

    # y beam
    for y_beam_name in y_beam_dict.keys():
        y_beam_tag = int(y_beam_dict[y_beam_name][6])
        first_node = int(y_beam_dict[y_beam_name][7])
        second_node = int(y_beam_dict[y_beam_name][8])

        num = y_beam_name.split("_")[-1]
        floor = int(y_beam_name.split("_")[1])
        x1 = float(x_grid[int(y_beam_name.split("_")[2])])
        y1 = float(y_grid[int(y_beam_name.split("_")[3])])
        x2 = float(x_grid[int(y_beam_name.split("_")[4])])
        y2 = float(y_grid[int(y_beam_name.split("_")[5])])
        # section_tag = section_floor[floor][0]
        section_tag = f"4{floor:02d}"

        op.element(
            "elasticBeamColumn",
            int(y_beam_tag),
            *[int(first_node), int(second_node)],
            int(section_tag),
            int(IDBeamYTransf),
        )


def fix_base_wo_rb(ph_node_file: str):
    # check files exist
    if os.path.exists(ph_node_file) == False:
        raise Exception("no such plastic hinges node file!")

    # extract txt files into dictionary
    with open(ph_node_file, newline="") as jsonfile:
        node_dict = json.load(jsonfile)

    for node in node_dict.keys():
        node_tag = int(node_dict[node][0])
        if node.split("_")[1] == "1":
            # fix(nodeTag, *constrValues)¶
            op.fix(int(node_tag), *[1, 1, 1, 1, 1, 1])


def rigid_diaphragm(
    floor_node_file: str, master_node_file: str, z_grid_file: str, ph_or_not="yes"
):

    # check files exist
    if os.path.exists(floor_node_file) == False:
        raise Exception("no such floor node file!")

    if os.path.exists(master_node_file) == False:
        raise Exception("no such master node file!")

    if os.path.exists(z_grid_file) == False:
        raise Exception("no such z grid file!")

    # extract txt files into dictionary
    with open(floor_node_file, newline="") as jsonfile:
        floor_node_dict = json.load(jsonfile)

    with open(master_node_file, newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)

    z_grid_open = open(z_grid_file, "r").read()
    z_grid = z_grid_open.split(" ")
    pop_list = []
    for j in range(len(z_grid)):
        if z_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        z_grid.pop(i)

    floor_dict = {}
    floor_list = []

    stories = [int(i) for i in range(2, len(z_grid) + 1)]

    for floor_node in floor_node_dict.keys():
        if ph_or_not == "yes":
            floor = floor_node.split("_")[1]
            floor_node_tag = int(floor_node_dict[floor_node][0])
            if int(floor) in floor_list:
                former_list = floor_dict[int(floor)]
                former_list += [floor_node_tag]
                floor_dict[int(floor)] = former_list

            else:
                floor_dict[int(floor)] = [floor_node_tag]
                floor_list += [int(floor)]
        elif ph_or_not == "no":
            if floor_node.split("_")[-1] == "000":
                floor = floor_node.split("_")[1]
                floor_node_tag = int(floor_node_dict[floor_node][0])
                if int(floor) in floor_list:
                    former_list = floor_dict[int(floor)]
                    former_list += [floor_node_tag]
                    floor_dict[int(floor)] = former_list

                else:
                    floor_dict[int(floor)] = [floor_node_tag]
                    floor_list += [int(floor)]

    for master_node in master_node_dict.keys():
        floor = master_node.split("_")[1]
        master_node_tag = master_node_dict[master_node][3]

        if int(floor) in stories:
            op.fix(int(master_node_tag), *[0, 0, 1, 1, 1, 0])
            slave_nodes_list = [int(node) for node in floor_dict[int(floor)]]
            op.rigidDiaphragm(3, int(master_node_tag), *slave_nodes_list)


def modal_analysis(z_grid_file: str, modal_file_name: str, solver="-fullGenLapack"):
    """
    solver = '-genBandArpack'   or  '-fullGenLapack',
    """
    # extract z grid
    z_grid_open = open(z_grid_file, "r").read()
    z_grid = z_grid_open.split(" ")
    pop_list = []
    for j in range(len(z_grid)):
        if z_grid[j] == "":
            pop_list += [j]
    pop_list.reverse()
    for i in pop_list:
        z_grid.pop(i)

    # num modes = stories
    num_mode = len(z_grid) - 1
    # eigen(solver='-genBandArpack', numEigenvalues)
    op.eigen(solver, num_mode)
    # modalProperties(<'-print'>, <'-file', reportFileName>, <'-unorm'>, <'-return'>)
    op.modalProperties("-print", "-file", modal_file_name)


def rayleigh_damping(modal_results_file: str):
    if os.path.exists(modal_results_file) == False:
        raise Exception("no such modal periods file!")
        return
    # extract modal periods
    modal_results_open = open(modal_results_file, "r").readlines()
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

    if (first_mode_T - second_mode_T) / first_mode_T <= 0.01:
        second_mode_T = third_mode_T

    w1 = 2 * np.pi / first_mode_T
    w2 = 2 * np.pi / second_mode_T

    damping_ratio = 0.05
    a0 = damping_ratio * 2 * (1 / w1 - 1 / w2) / (1 / (w1**2) - 1 / (w2**2))
    a1 = damping_ratio * 2 / (w1 + w2)
    # rayleigh(alphaM, betaK, betaKinit, betaKcomm)¶
    op.rayleigh(a0, a1, 0, 0)


def assign_ground_motion_bidir(ground_motion_x: str, ground_motion_y: str, dt: float):
    # timeSeries('Path', tag, '-dt', dt=0.0, '-values', *values, '-time', *time, '-filePath', filePath='', '-fileTime', fileTime='', '-factor', factor=1.0, '-startTime', startTime=0.0, '-useLast', '-prependZero')
    op.timeSeries(
        "Path", 1, "-dt", dt, "-filePath", ground_motion_x, "-factor", 0.1
    )  # peer original data should be in unit mm/s2
    op.timeSeries(
        "Path", 2, "-dt", dt, "-filePath", ground_motion_y, "-factor", 0.1
    )  # peer original data should be in unit mm/s2

    # pattern('UniformExcitation', patternTag, dir, '-disp', dispSeriesTag, '-vel', velSeriesTag, '-accel', accelSeriesTag, '-vel0', vel0, '-fact', fact)
    op.pattern("UniformExcitation", 6, 1, "-accel", 1)
    op.pattern("UniformExcitation", 7, 2, "-accel", 2)

    file = np.loadtxt(ground_motion_x)
    gm = file[:]
    total_duration = len(gm) / 50

    return total_duration


def run_dynamic_analysis(
    total_duration: float,
    total_time_step: int,
    master_node_file: str,
    ph_node_file: str,
    inn_column_ph_file: str,
    inn_column_file: str,
    out_column_ph_file: str,
    out_column_file: str,
    x_beam_ph_file: str,
    y_beam_ph_file: str,
    result_dir: str,
):

    # read master node
    if os.path.exists(master_node_file) == False:
        raise Exception("no such master node file!")

    if os.path.exists(ph_node_file) == False:
        raise Exception("no such plastic hinges node file!")

    if os.path.exists(out_column_ph_file) == False:
        raise Exception("no such outer column with plastic hinges file!")

    if os.path.exists(out_column_file) == False:
        raise Exception("no such outer column file!")

    if os.path.exists(inn_column_ph_file) == False:
        raise Exception("no such inner column with plastic hinges file!")

    if os.path.exists(inn_column_file) == False:
        raise Exception("no such inner column file!")

    if os.path.exists(x_beam_ph_file) == False:
        raise Exception("no such x beam with plastic hinges file!")

    if os.path.exists(y_beam_ph_file) == False:
        raise Exception("no such y beam with plastic hinges file!")

    with open(out_column_ph_file, newline="") as jsonfile:
        out_column_ph_dict = json.load(jsonfile)
    with open(out_column_file, newline="") as jsonfile:
        out_column_dict = json.load(jsonfile)
    with open(inn_column_ph_file, newline="") as jsonfile:
        inn_column_ph_dict = json.load(jsonfile)
    with open(inn_column_file, newline="") as jsonfile:
        inn_column_dict = json.load(jsonfile)
    with open(x_beam_ph_file, newline="") as jsonfile:
        x_beam_ph_dict = json.load(jsonfile)
    with open(y_beam_ph_file, newline="") as jsonfile:
        y_beam_ph_dict = json.load(jsonfile)

    with open(master_node_file, newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)

    with open(ph_node_file, newline="") as jsonfile:
        ph_node_dict = json.load(jsonfile)

    # dynamic analysis settings
    # constraints('Transformation')
    op.constraints("Transformation")
    # numberer('RCM')
    op.numberer("RCM")
    # system('BandGen')
    op.system("UmfPack")
    # test('EnergyIncr', tol, iter, pFlag=0, nType=2)
    op.test("EnergyIncr", 0.01, 200)  # original tol =  0.0001
    #  algorithm('KrylovNewton', iterate='current', increment='current', maxDim=3)
    op.algorithm("KrylovNewton", 200)
    # integrator('Newmark', gamma, beta, '-form', form)
    op.integrator("Newmark", 0.5, 0.25)

    # save results
    # save master node

    master_node_tag_list = []
    for master_node in master_node_dict.keys():
        master_node_tag = int(master_node_dict[master_node][3])
        master_node_tag_list += [master_node_tag]

    # acc
    master_node_acc_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_acc_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    master_node_vel_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_vel_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    master_node_dis_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_dis_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    master_node_eigen1_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen1_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    master_node_eigen2_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen2_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    master_node_eigen3_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen3_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen3_dict = pd.DataFrame(columns=col)

    # save nodes to FrameNode or PHNode
    frame_node_list = []
    PH_node_list = []
    for ph_node in ph_node_dict.keys():
        node_tag = int(ph_node_dict[ph_node][0])
        num = ph_node.split("_")[-1]
        if num == "000":
            frame_node_list += [node_tag]
        else:
            PH_node_list += [node_tag]

    # PH node
    # acc
    PH_node_acc_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_acc_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    PH_node_vel_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_vel_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    PH_node_dis_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_dis_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    PH_node_eigen1_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen1_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    PH_node_eigen2_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen2_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    PH_node_eigen3_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen3_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen3_dict = pd.DataFrame(columns=col)

    # Frame node
    # acc
    frame_node_acc_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_acc_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    frame_node_vel_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_vel_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    frame_node_dis_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_dis_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    frame_node_eigen1_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen1_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    frame_node_eigen2_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen2_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    frame_node_eigen3_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen3_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen3_dict = pd.DataFrame(columns=col)

    inn_column_tag_list = []
    out_column_tag_list = []
    x_beam_tag_list = []
    y_beam_tag_list = []

    for column_name in out_column_ph_dict.keys():
        column_tag = int(out_column_ph_dict[column_name][0])
        num = column_name.split("_")[-1]
        out_column_tag_list += [column_tag]

    for column_name in out_column_dict.keys():
        column_tag = int(out_column_dict[column_name][6])
        num = column_name.split("_")[-1]
        if column_tag not in out_column_tag_list:
            out_column_tag_list += [column_tag]

    # outer column
    # force
    out_column_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in out_column_tag_list:
        for dof in out_column_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    out_column_force_dict = pd.DataFrame(columns=col)

    for column_name in inn_column_ph_dict.keys():
        column_tag = int(inn_column_ph_dict[column_name][0])
        num = column_name.split("_")[-1]
        inn_column_tag_list += [column_tag]

    for column_name in inn_column_dict.keys():
        column_tag = int(inn_column_dict[column_name][6])
        num = column_name.split("_")[-1]

        if column_tag not in inn_column_tag_list:
            inn_column_tag_list += [column_tag]

    # inner column
    # force
    inn_column_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in inn_column_tag_list:
        for dof in inn_column_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    inn_column_force_dict = pd.DataFrame(columns=col)

    # xbeam
    for xbeam_name in x_beam_ph_dict.keys():
        xbeam_tag = int(x_beam_ph_dict[xbeam_name][0])
        num = xbeam_name.split("_")[-1]
        x_beam_tag_list += [xbeam_tag]
    # x beam
    # force
    x_beam_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in x_beam_tag_list:
        for dof in x_beam_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    x_beam_force_dict = pd.DataFrame(columns=col)

    for ybeam_name in y_beam_ph_dict.keys():
        ybeam_tag = int(y_beam_ph_dict[ybeam_name][0])
        num = ybeam_name.split("_")[-1]
        y_beam_tag_list += [ybeam_tag]

    # y beam
    # force
    y_beam_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in y_beam_tag_list:
        for dof in y_beam_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    y_beam_force_dict = pd.DataFrame(columns=col)

    # if do adaptive time step
    op.analysis("Transient")
    initial_time_increment = total_duration / total_time_step
    # settings
    max_factor = 1.0
    min_factor = 10 ** (-4)  # original 10**(-7)
    max_factor_increment = 1.5
    min_factor_increment = 10 ** (-4)  # original 10**(-7)
    max_iter = 200
    desired_iter = 100

    # Additional Initialization
    finished_time_duration = 0
    finished_time_steps = 1
    initial_time_increment = total_duration / total_time_step
    factor = 1.0
    old_factor = factor
    time_tolerance = initial_time_increment * (10 ** (-4))  # original 10**(-7)
    keep_doing = True

    # record time and stop the analysis if it run over a time limit
    start_time = time.time()
    time_limit = 48 * 60 * 60  # 1000hr
    end_time = start_time + time_limit
    while keep_doing == True:
        # check analysis time doesnt exceed time limitation
        if time.time() >= end_time:
            print(f"Analysis failed due to time limitation of {time_limit/60/60}hr")
            break

        else:
            # check end of the analysis
            if finished_time_duration >= total_duration:
                print("Response-history analysis finished!")

                # write all dictionary to csv files
                # master node
                master_node_dir = result_dir + "/MasterNode"
                if os.path.exists(master_node_dir) == False:
                    os.mkdir(master_node_dir)
                master_node_acc_file = master_node_dir + "/acc.csv"
                master_node_acc_dict.to_csv(master_node_acc_file)
                master_node_vel_file = master_node_dir + "/vel.csv"
                master_node_vel_dict.to_csv(master_node_vel_file)
                master_node_dis_file = master_node_dir + "/dis.csv"
                master_node_dis_dict.to_csv(master_node_dis_file)
                master_node_eigen1_file = master_node_dir + "/eigen1.csv"
                master_node_eigen1_dict.to_csv(master_node_eigen1_file)
                master_node_eigen2_file = master_node_dir + "/eigen2.csv"
                master_node_eigen2_dict.to_csv(master_node_eigen2_file)
                master_node_eigen3_file = master_node_dir + "/eigen3.csv"
                master_node_eigen3_dict.to_csv(master_node_eigen3_file)

                # PH node
                PH_node_dir = result_dir + "/PHNode"
                if os.path.exists(PH_node_dir) == False:
                    os.mkdir(PH_node_dir)
                PH_node_acc_file = PH_node_dir + "/acc.csv"
                PH_node_acc_dict.to_csv(PH_node_acc_file)
                PH_node_vel_file = PH_node_dir + "/vel.csv"
                PH_node_vel_dict.to_csv(PH_node_vel_file)
                PH_node_dis_file = PH_node_dir + "/dis.csv"
                PH_node_dis_dict.to_csv(PH_node_dis_file)
                PH_node_eigen1_file = PH_node_dir + "/eigen1.csv"
                PH_node_eigen1_dict.to_csv(PH_node_eigen1_file)
                PH_node_eigen2_file = PH_node_dir + "/eigen2.csv"
                PH_node_eigen2_dict.to_csv(PH_node_eigen2_file)
                PH_node_eigen3_file = PH_node_dir + "/eigen3.csv"
                PH_node_eigen3_dict.to_csv(PH_node_eigen3_file)

                # frame node
                frame_node_dir = result_dir + "/FrameNode"
                if os.path.exists(frame_node_dir) == False:
                    os.mkdir(frame_node_dir)
                frame_node_acc_file = frame_node_dir + "/acc.csv"
                frame_node_acc_dict.to_csv(frame_node_acc_file)
                frame_node_vel_file = frame_node_dir + "/vel.csv"
                frame_node_vel_dict.to_csv(frame_node_vel_file)
                frame_node_dis_file = frame_node_dir + "/dis.csv"
                frame_node_dis_dict.to_csv(frame_node_dis_file)
                frame_node_eigen1_file = frame_node_dir + "/eigen1.csv"
                frame_node_eigen1_dict.to_csv(frame_node_eigen1_file)
                frame_node_eigen2_file = frame_node_dir + "/eigen2.csv"
                frame_node_eigen2_dict.to_csv(frame_node_eigen2_file)
                frame_node_eigen3_file = frame_node_dir + "/eigen3.csv"
                frame_node_eigen3_dict.to_csv(frame_node_eigen3_file)

                ph_out_col_ele_dir = result_dir + "/OutColElement"
                ph_inn_col_ele_dir = result_dir + "/InnColElement"
                ph_xbeam_ele_dir = result_dir + "/XBeamElement"
                ph_ybeam_ele_dir = result_dir + "/YBeamElement"

                if os.path.exists(ph_out_col_ele_dir) == False:
                    os.mkdir(ph_out_col_ele_dir)

                out_column_force_file = ph_out_col_ele_dir + "/force.csv"
                out_column_force_dict.to_csv(out_column_force_file)

                if os.path.exists(ph_inn_col_ele_dir) == False:
                    os.mkdir(ph_inn_col_ele_dir)

                inn_column_force_file = ph_inn_col_ele_dir + "/force.csv"
                inn_column_force_dict.to_csv(inn_column_force_file)

                if os.path.exists(ph_xbeam_ele_dir) == False:
                    os.mkdir(ph_xbeam_ele_dir)

                x_beam_force_file = ph_xbeam_ele_dir + "/force.csv"
                x_beam_force_dict.to_csv(x_beam_force_file)

                if os.path.exists(ph_ybeam_ele_dir) == False:
                    os.mkdir(ph_ybeam_ele_dir)

                y_beam_force_file = ph_ybeam_ele_dir + "/force.csv"
                y_beam_force_dict.to_csv(y_beam_force_file)

                # write a finish.txt file
                finish_file = result_dir + "/finish_dynamic.txt"
                done_time = time.time()
                with open(finish_file, "w") as file:
                    file.write("Finish Dynamic Analysis! \n")
                    file.write(f"Start at time {time.ctime(start_time)}\n")
                    file.write(f"Ends at time {time.ctime(done_time)}\n")
                    file.write(f"Total time cost {(done_time-start_time)/3600}hr\n")

                break
            # compute time increment
            time_increment = initial_time_increment * factor
            if (finished_time_duration + time_increment) > (
                total_duration - time_tolerance
            ):
                time_increment = total_duration - finished_time_duration

            # update integrator
            op.integrator("Newmark", 0.5, 0.25)

            # analyze(numIncr=1, dt=0.0, dtMin=0.0, dtMax=0.0, Jd=0)
            Success = op.analyze(1, time_increment)

            # update common variable
            if Success == 0:
                num_iter = op.testIter()
                norms = op.testNorms()
                finished_time_duration = finished_time_duration + time_increment
                finished_percentage = finished_time_duration / total_duration
                if num_iter > 0:
                    error_norm = norms[num_iter - 1]
                else:
                    error_num = 0.0
            # check convergence
            if Success == 0:
                # print statistics
                print(
                    f"Time Steps:{finished_time_steps} | Time : {finished_time_duration:.3f} | Iterations: {num_iter} | Norm: {error_norm:.6f} | Progress: {finished_percentage*100:.2f}%"
                )

                # record everything in dictionary first
                # master node
                master_node_acc_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                master_node_vel_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                master_node_dis_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for master_node_tag in master_node_tag_list:
                    # acc
                    for dof in master_node_acc_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        acc = op.nodeAccel(master_node_tag, dof)
                        master_node_acc_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(acc)
                        )
                    # vel
                    for dof in master_node_vel_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        vel = op.nodeVel(master_node_tag, dof)
                        master_node_vel_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(vel)
                        )
                    # dis
                    for dof in master_node_dis_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        dis = op.nodeDisp(master_node_tag, dof)
                        master_node_dis_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(dis)
                        )

                    # eigen
                    if finished_time_steps == 1:
                        for dof in master_node_eigen1_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 1, dof)
                            master_node_eigen1_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in master_node_eigen2_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 2, dof)
                            master_node_eigen2_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in master_node_eigen3_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 3, dof)
                            master_node_eigen3_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))

                # PH node
                PH_node_acc_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                PH_node_vel_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                PH_node_dis_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for PH_node_tag in PH_node_list:
                    # acc
                    for dof in PH_node_acc_dofs:
                        col_name = str(PH_node_tag) + "dof" + str(dof)
                        acc = op.nodeAccel(PH_node_tag, dof)
                        PH_node_acc_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(acc)
                        )
                    # vel
                    for dof in PH_node_vel_dofs:
                        col_name = str(PH_node_tag) + "dof" + str(dof)
                        vel = op.nodeVel(PH_node_tag, dof)
                        PH_node_vel_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(vel)
                        )
                    for dof in PH_node_dis_dofs:
                        col_name = str(PH_node_tag) + "dof" + str(dof)
                        dis = op.nodeDisp(PH_node_tag, dof)
                        PH_node_dis_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(dis)
                        )

                    # eigen
                    if finished_time_steps == 1:
                        for dof in PH_node_eigen1_dofs:
                            col_name = str(PH_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(PH_node_tag, 1, dof)
                            PH_node_eigen1_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(eigen))
                            )
                        for dof in PH_node_eigen2_dofs:
                            col_name = str(PH_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(PH_node_tag, 2, dof)
                            PH_node_eigen2_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(eigen))
                            )
                        for dof in PH_node_eigen3_dofs:
                            col_name = str(PH_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(PH_node_tag, 3, dof)
                            PH_node_eigen3_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(eigen))
                            )

                # Frame node
                frame_node_acc_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                frame_node_vel_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                frame_node_dis_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for frame_node_tag in frame_node_list:
                    # acc
                    for dof in frame_node_acc_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        acc = op.nodeAccel(frame_node_tag, dof)
                        frame_node_acc_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(acc)
                        )
                    # vel
                    for dof in frame_node_vel_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        vel = op.nodeVel(frame_node_tag, dof)
                        frame_node_vel_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(vel)
                        )
                    # dis
                    for dof in frame_node_dis_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        dis = op.nodeDisp(frame_node_tag, dof)
                        frame_node_dis_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(dis)
                        )

                    # eigen
                    if finished_time_steps == 1:
                        for dof in frame_node_eigen1_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 1, dof)
                            frame_node_eigen1_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in frame_node_eigen2_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 2, dof)
                            frame_node_eigen2_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in frame_node_eigen3_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 3, dof)
                            frame_node_eigen3_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))

                # outer column
                out_column_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                for col_tag in out_column_tag_list:
                    # force
                    for dof in out_column_force_dofs:
                        col_name = str(col_tag) + "dof" + str(dof)
                        basforce = op.eleResponse(col_tag, *["force"])
                        out_column_force_dict.loc[finished_time_steps, col_name] = (
                            float("{:.3e}".format(basforce[dof - 1]))
                        )

                # inner column
                inn_column_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                for col_tag in inn_column_tag_list:
                    # force
                    for dof in inn_column_force_dofs:
                        col_name = str(col_tag) + "dof" + str(dof)
                        basforce = op.eleResponse(col_tag, *["force"])
                        inn_column_force_dict.loc[finished_time_steps, col_name] = (
                            float("{:.3e}".format(basforce[dof - 1]))
                        )

                # x beam column
                x_beam_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for beam_tag in x_beam_tag_list:
                    # force
                    for dof in x_beam_force_dofs:
                        col_name = str(beam_tag) + "dof" + str(dof)
                        basforce = op.eleResponse(beam_tag, *["force"])
                        x_beam_force_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(basforce[dof - 1])
                        )

                # y beam column
                y_beam_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for beam_tag in y_beam_tag_list:
                    # force
                    for dof in y_beam_force_dofs:
                        col_name = str(beam_tag) + "dof" + str(dof)
                        basforce = op.eleResponse(beam_tag, *["force"])
                        y_beam_force_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(basforce[dof - 1])
                        )

                # update adaptive factor
                factor_increment = min(max_factor_increment, desired_iter / num_iter)

                factor = factor * factor_increment
                if factor > max_factor:
                    factor = max_factor
                if factor > old_factor:
                    print(
                        f"Increasing increment factor due to faster convergence. Factor = {factor}"
                    )

                old_factor = factor

                finished_time_steps += 1

            else:
                # update adaptive factor
                factor_increment = max(min_factor_increment, desired_iter / max_iter)
                factor = factor * factor_increment
                print(
                    f"Reducing increment factor due to non convergence. Factor = {factor}"
                )
                if factor < min_factor:
                    print(
                        f"ERROR: current factor is less then the minimum allowed ({factor} < {min_factor})"
                    )
                    print(f"ERROR: the analysis did not converge")
                    keep_doing = False


def run_dynamic_analysis_no_PH(
    total_duration: float,
    total_time_step: int,
    master_node_file: str,
    ph_node_file: str,
    inn_column_ph_file: str,
    inn_column_file: str,
    out_column_ph_file: str,
    out_column_file: str,
    x_beam_ph_file: str,
    y_beam_ph_file: str,
    result_dir: str,
):

    # read master node
    if os.path.exists(master_node_file) == False:
        raise Exception("no such master node file!")

    if os.path.exists(ph_node_file) == False:
        raise Exception("no such plastic hinges node file!")

    if os.path.exists(out_column_ph_file) == False:
        raise Exception("no such outer column with plastic hinges file!")

    if os.path.exists(out_column_file) == False:
        raise Exception("no such outer column file!")

    if os.path.exists(inn_column_ph_file) == False:
        raise Exception("no such inner column with plastic hinges file!")

    if os.path.exists(inn_column_file) == False:
        raise Exception("no such inner column file!")

    if os.path.exists(x_beam_ph_file) == False:
        raise Exception("no such x beam with plastic hinges file!")

    if os.path.exists(y_beam_ph_file) == False:
        raise Exception("no such y beam with plastic hinges file!")

    with open(out_column_ph_file, newline="") as jsonfile:
        out_column_ph_dict = json.load(jsonfile)
    with open(out_column_file, newline="") as jsonfile:
        out_column_dict = json.load(jsonfile)
    with open(inn_column_ph_file, newline="") as jsonfile:
        inn_column_ph_dict = json.load(jsonfile)
    with open(inn_column_file, newline="") as jsonfile:
        inn_column_dict = json.load(jsonfile)
    with open(x_beam_ph_file, newline="") as jsonfile:
        x_beam_ph_dict = json.load(jsonfile)
    with open(y_beam_ph_file, newline="") as jsonfile:
        y_beam_ph_dict = json.load(jsonfile)

    with open(master_node_file, newline="") as jsonfile:
        master_node_dict = json.load(jsonfile)

    with open(ph_node_file, newline="") as jsonfile:
        ph_node_dict = json.load(jsonfile)

    # dynamic analysis settings
    # constraints('Transformation')
    op.constraints("Transformation")
    # numberer('RCM')
    op.numberer("RCM")
    # system('BandGen')
    op.system("UmfPack")
    # test('EnergyIncr', tol, iter, pFlag=0, nType=2)
    op.test("EnergyIncr", 0.01, 200)  # original tol =  0.0001
    #  algorithm('KrylovNewton', iterate='current', increment='current', maxDim=3)
    op.algorithm("KrylovNewton", 200)
    # integrator('Newmark', gamma, beta, '-form', form)
    op.integrator("Newmark", 0.5, 0.25)

    # save results
    # save master node

    master_node_tag_list = []
    for master_node in master_node_dict.keys():
        master_node_tag = int(master_node_dict[master_node][3])
        master_node_tag_list += [master_node_tag]

    # acc
    master_node_acc_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_acc_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    master_node_vel_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_vel_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    master_node_dis_dofs = [1, 2]
    col = ["Time"]
    for master_node_tag in master_node_tag_list:
        for dof in master_node_dis_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    master_node_eigen1_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen1_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    master_node_eigen2_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen2_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    master_node_eigen3_dofs = [1, 2, 6]
    col = []
    for master_node_tag in master_node_tag_list:
        for dof in master_node_eigen3_dofs:
            col_name = str(master_node_tag) + "dof" + str(dof)
            col += [col_name]
    master_node_eigen3_dict = pd.DataFrame(columns=col)

    # save nodes to FrameNode or PHNode
    frame_node_list = []
    PH_node_list = []
    for ph_node in ph_node_dict.keys():
        node_tag = int(ph_node_dict[ph_node][0])
        num = ph_node.split("_")[-1]
        if num == "000":
            frame_node_list += [node_tag]
        else:
            PH_node_list += [node_tag]

    # PH node
    # acc
    PH_node_acc_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_acc_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    PH_node_vel_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_vel_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    PH_node_dis_dofs = [1, 2]
    col = ["Time"]
    for PH_node_tag in PH_node_list:
        for dof in PH_node_dis_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    PH_node_eigen1_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen1_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    PH_node_eigen2_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen2_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    PH_node_eigen3_dofs = [1, 2, 6]
    col = []
    for PH_node_tag in PH_node_list:
        for dof in PH_node_eigen3_dofs:
            col_name = str(PH_node_tag) + "dof" + str(dof)
            col += [col_name]
    PH_node_eigen3_dict = pd.DataFrame(columns=col)

    # Frame node
    # acc
    frame_node_acc_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_acc_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_acc_dict = pd.DataFrame(columns=col)

    # vel
    frame_node_vel_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_vel_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_vel_dict = pd.DataFrame(columns=col)

    # dis
    frame_node_dis_dofs = [1, 2]
    col = ["Time"]
    for frame_node_tag in frame_node_list:
        for dof in frame_node_dis_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_dis_dict = pd.DataFrame(columns=col)

    # eigen 1
    frame_node_eigen1_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen1_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen1_dict = pd.DataFrame(columns=col)

    # eigen 2
    frame_node_eigen2_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen2_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen2_dict = pd.DataFrame(columns=col)

    # eigen 3
    frame_node_eigen3_dofs = [1, 2, 6]
    col = []
    for frame_node_tag in frame_node_list:
        for dof in frame_node_eigen3_dofs:
            col_name = str(frame_node_tag) + "dof" + str(dof)
            col += [col_name]
    frame_node_eigen3_dict = pd.DataFrame(columns=col)

    inn_column_tag_list = []
    out_column_tag_list = []
    x_beam_tag_list = []
    y_beam_tag_list = []

    for column_name in out_column_ph_dict.keys():
        column_tag = int(out_column_ph_dict[column_name][0])
        num = column_name.split("_")[-1]
        out_column_tag_list += [column_tag]

    for column_name in out_column_dict.keys():
        column_tag = int(out_column_dict[column_name][6])
        num = column_name.split("_")[-1]
        if column_tag not in out_column_tag_list:
            out_column_tag_list += [column_tag]

    # outer column
    # force
    out_column_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in out_column_tag_list:
        for dof in out_column_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    out_column_force_dict = pd.DataFrame(columns=col)

    for column_name in inn_column_ph_dict.keys():
        column_tag = int(inn_column_ph_dict[column_name][0])
        num = column_name.split("_")[-1]
        inn_column_tag_list += [column_tag]

    for column_name in inn_column_dict.keys():
        column_tag = int(inn_column_dict[column_name][6])
        num = column_name.split("_")[-1]

        if column_tag not in inn_column_tag_list:
            inn_column_tag_list += [column_tag]

    # inner column
    # force
    inn_column_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in inn_column_tag_list:
        for dof in inn_column_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    inn_column_force_dict = pd.DataFrame(columns=col)

    # xbeam
    for xbeam_name in x_beam_ph_dict.keys():
        xbeam_tag = int(x_beam_ph_dict[xbeam_name][0])
        num = xbeam_name.split("_")[-1]
        x_beam_tag_list += [xbeam_tag]
    # x beam
    # force
    x_beam_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in x_beam_tag_list:
        for dof in x_beam_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    x_beam_force_dict = pd.DataFrame(columns=col)

    for ybeam_name in y_beam_ph_dict.keys():
        ybeam_tag = int(y_beam_ph_dict[ybeam_name][0])
        num = ybeam_name.split("_")[-1]
        y_beam_tag_list += [ybeam_tag]

    # y beam
    # force
    y_beam_force_dofs = [1, 2, 3, 4, 5, 6]
    col = ["Time"]
    for col_tag in y_beam_tag_list:
        for dof in y_beam_force_dofs:
            col_name = str(col_tag) + "dof" + str(dof)
            col += [col_name]
    y_beam_force_dict = pd.DataFrame(columns=col)

    # if do adaptive time step
    op.analysis("Transient")
    initial_time_increment = total_duration / total_time_step
    # settings
    max_factor = 1.0
    min_factor = 10 ** (-4)  # original 10**(-7)
    max_factor_increment = 1.5
    min_factor_increment = 10 ** (-4)  # original 10**(-7)
    max_iter = 200
    desired_iter = 100

    # Additional Initialization
    finished_time_duration = 0
    finished_time_steps = 1
    initial_time_increment = total_duration / total_time_step
    factor = 1.0
    old_factor = factor
    time_tolerance = initial_time_increment * (10 ** (-4))  # original 10**(-7)
    keep_doing = True

    # record time and stop the analysis if it run over a time limit
    start_time = time.time()
    time_limit = 48 * 60 * 60  # 1000hr
    end_time = start_time + time_limit
    while keep_doing == True:
        # check analysis time doesnt exceed time limitation
        if time.time() >= end_time:
            print(f"Analysis failed due to time limitation of {time_limit/60/60}hr")
            break

        else:
            # check end of the analysis
            if finished_time_duration >= total_duration:
                print("Response-history analysis finished!")

                # write all dictionary to csv files
                # master node
                master_node_dir = result_dir + "/MasterNode"
                if os.path.exists(master_node_dir) == False:
                    os.mkdir(master_node_dir)
                master_node_acc_file = master_node_dir + "/acc.csv"
                master_node_acc_dict.to_csv(master_node_acc_file)
                master_node_vel_file = master_node_dir + "/vel.csv"
                master_node_vel_dict.to_csv(master_node_vel_file)
                master_node_dis_file = master_node_dir + "/dis.csv"
                master_node_dis_dict.to_csv(master_node_dis_file)
                master_node_eigen1_file = master_node_dir + "/eigen1.csv"
                master_node_eigen1_dict.to_csv(master_node_eigen1_file)
                master_node_eigen2_file = master_node_dir + "/eigen2.csv"
                master_node_eigen2_dict.to_csv(master_node_eigen2_file)
                master_node_eigen3_file = master_node_dir + "/eigen3.csv"
                master_node_eigen3_dict.to_csv(master_node_eigen3_file)

                # PH node
                PH_node_dir = result_dir + "/PHNode"
                if os.path.exists(PH_node_dir) == False:
                    os.mkdir(PH_node_dir)
                PH_node_acc_file = PH_node_dir + "/acc.csv"
                PH_node_acc_dict.to_csv(PH_node_acc_file)
                PH_node_vel_file = PH_node_dir + "/vel.csv"
                PH_node_vel_dict.to_csv(PH_node_vel_file)
                PH_node_dis_file = PH_node_dir + "/dis.csv"
                PH_node_dis_dict.to_csv(PH_node_dis_file)
                PH_node_eigen1_file = PH_node_dir + "/eigen1.csv"
                PH_node_eigen1_dict.to_csv(PH_node_eigen1_file)
                PH_node_eigen2_file = PH_node_dir + "/eigen2.csv"
                PH_node_eigen2_dict.to_csv(PH_node_eigen2_file)
                PH_node_eigen3_file = PH_node_dir + "/eigen3.csv"
                PH_node_eigen3_dict.to_csv(PH_node_eigen3_file)

                # frame node
                frame_node_dir = result_dir + "/FrameNode"
                if os.path.exists(frame_node_dir) == False:
                    os.mkdir(frame_node_dir)
                frame_node_acc_file = frame_node_dir + "/acc.csv"
                frame_node_acc_dict.to_csv(frame_node_acc_file)
                frame_node_vel_file = frame_node_dir + "/vel.csv"
                frame_node_vel_dict.to_csv(frame_node_vel_file)
                frame_node_dis_file = frame_node_dir + "/dis.csv"
                frame_node_dis_dict.to_csv(frame_node_dis_file)
                frame_node_eigen1_file = frame_node_dir + "/eigen1.csv"
                frame_node_eigen1_dict.to_csv(frame_node_eigen1_file)
                frame_node_eigen2_file = frame_node_dir + "/eigen2.csv"
                frame_node_eigen2_dict.to_csv(frame_node_eigen2_file)
                frame_node_eigen3_file = frame_node_dir + "/eigen3.csv"
                frame_node_eigen3_dict.to_csv(frame_node_eigen3_file)

                ph_out_col_ele_dir = result_dir + "/OutColElement"
                ph_inn_col_ele_dir = result_dir + "/InnColElement"
                ph_xbeam_ele_dir = result_dir + "/XBeamElement"
                ph_ybeam_ele_dir = result_dir + "/YBeamElement"

                if os.path.exists(ph_out_col_ele_dir) == False:
                    os.mkdir(ph_out_col_ele_dir)

                out_column_force_file = ph_out_col_ele_dir + "/force.csv"
                out_column_force_dict.to_csv(out_column_force_file)

                if os.path.exists(ph_inn_col_ele_dir) == False:
                    os.mkdir(ph_inn_col_ele_dir)

                inn_column_force_file = ph_inn_col_ele_dir + "/force.csv"
                inn_column_force_dict.to_csv(inn_column_force_file)

                if os.path.exists(ph_xbeam_ele_dir) == False:
                    os.mkdir(ph_xbeam_ele_dir)

                x_beam_force_file = ph_xbeam_ele_dir + "/force.csv"
                x_beam_force_dict.to_csv(x_beam_force_file)

                if os.path.exists(ph_ybeam_ele_dir) == False:
                    os.mkdir(ph_ybeam_ele_dir)

                y_beam_force_file = ph_ybeam_ele_dir + "/force.csv"
                y_beam_force_dict.to_csv(y_beam_force_file)

                # write a finish.txt file
                finish_file = result_dir + "/finish_dynamic.txt"
                done_time = time.time()
                with open(finish_file, "w") as file:
                    file.write("Finish Dynamic Analysis! \n")
                    file.write(f"Start at time {time.ctime(start_time)}\n")
                    file.write(f"Ends at time {time.ctime(done_time)}\n")
                    file.write(f"Total time cost {(done_time-start_time)/3600}hr\n")

                break
            # compute time increment
            time_increment = initial_time_increment * factor
            if (finished_time_duration + time_increment) > (
                total_duration - time_tolerance
            ):
                time_increment = total_duration - finished_time_duration

            # update integrator
            op.integrator("Newmark", 0.5, 0.25)

            # analyze(numIncr=1, dt=0.0, dtMin=0.0, dtMax=0.0, Jd=0)
            Success = op.analyze(1, time_increment)

            # update common variable
            if Success == 0:
                num_iter = op.testIter()
                norms = op.testNorms()
                finished_time_duration = finished_time_duration + time_increment
                finished_percentage = finished_time_duration / total_duration
                if num_iter > 0:
                    error_norm = norms[num_iter - 1]
                else:
                    error_num = 0.0
            # check convergence
            if Success == 0:
                # print statistics
                print(
                    f"Time Steps:{finished_time_steps} | Time : {finished_time_duration:.3f} | Iterations: {num_iter} | Norm: {error_norm:.6f} | Progress: {finished_percentage*100:.2f}%"
                )

                # record everything in dictionary first
                # master node
                master_node_acc_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                master_node_vel_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                master_node_dis_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for master_node_tag in master_node_tag_list:
                    # acc
                    for dof in master_node_acc_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        acc = op.nodeAccel(master_node_tag, dof)
                        master_node_acc_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(acc)
                        )
                    # vel
                    for dof in master_node_vel_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        vel = op.nodeVel(master_node_tag, dof)
                        master_node_vel_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(vel)
                        )
                    # dis
                    for dof in master_node_dis_dofs:
                        col_name = str(master_node_tag) + "dof" + str(dof)
                        dis = op.nodeDisp(master_node_tag, dof)
                        master_node_dis_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(dis)
                        )

                    # eigen
                    if finished_time_steps == 1:
                        for dof in master_node_eigen1_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 1, dof)
                            master_node_eigen1_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in master_node_eigen2_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 2, dof)
                            master_node_eigen2_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in master_node_eigen3_dofs:
                            col_name = str(master_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(master_node_tag, 3, dof)
                            master_node_eigen3_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))

                # Frame node
                frame_node_acc_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                frame_node_vel_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                frame_node_dis_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for frame_node_tag in frame_node_list:
                    # acc
                    for dof in frame_node_acc_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        acc = op.nodeAccel(frame_node_tag, dof)
                        frame_node_acc_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(acc)
                        )
                    # vel
                    for dof in frame_node_vel_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        vel = op.nodeVel(frame_node_tag, dof)
                        frame_node_vel_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(vel)
                        )
                    # dis
                    for dof in frame_node_dis_dofs:
                        col_name = str(frame_node_tag) + "dof" + str(dof)
                        dis = op.nodeDisp(frame_node_tag, dof)
                        frame_node_dis_dict.loc[finished_time_steps, col_name] = float(
                            "{:.3e}".format(dis)
                        )

                    # eigen
                    if finished_time_steps == 1:
                        for dof in frame_node_eigen1_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 1, dof)
                            frame_node_eigen1_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in frame_node_eigen2_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 2, dof)
                            frame_node_eigen2_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))
                        for dof in frame_node_eigen3_dofs:
                            col_name = str(frame_node_tag) + "dof" + str(dof)
                            eigen = op.nodeEigenvector(frame_node_tag, 3, dof)
                            frame_node_eigen3_dict.loc[
                                finished_time_steps, col_name
                            ] = float("{:.3e}".format(eigen))

                # outer column
                out_column_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                for col_tag in out_column_tag_list:
                    # force
                    for dof in out_column_force_dofs:
                        col_name = str(col_tag) + "dof" + str(dof)
                        if list(str(col_tag))[-1] == "1":
                            # if the column is a plastic hinge, use the first dof to get the force
                            basforce = op.eleResponse(col_tag, *["force"])
                            out_column_force_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(basforce[dof - 1]))
                            )

                # inner column
                inn_column_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )
                for col_tag in inn_column_tag_list:
                    # force
                    for dof in inn_column_force_dofs:
                        col_name = str(col_tag) + "dof" + str(dof)
                        if list(str(col_tag))[-1] == "1":
                            basforce = op.eleResponse(col_tag, *["force"])
                            inn_column_force_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(basforce[dof - 1]))
                            )

                # x beam column
                x_beam_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for beam_tag in x_beam_tag_list:
                    # force
                    for dof in x_beam_force_dofs:
                        col_name = str(beam_tag) + "dof" + str(dof)
                        if list(str(beam_tag))[-1] == "1":
                            basforce = op.eleResponse(beam_tag, *["force"])
                            x_beam_force_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(basforce[dof - 1]))
                            )

                # y beam column
                y_beam_force_dict.loc[finished_time_steps, "Time"] = float(
                    "{:.4f}".format(finished_time_duration)
                )

                for beam_tag in y_beam_tag_list:
                    # force
                    for dof in y_beam_force_dofs:
                        col_name = str(beam_tag) + "dof" + str(dof)
                        if list(str(beam_tag))[-1] == "1":
                            basforce = op.eleResponse(beam_tag, *["force"])
                            y_beam_force_dict.loc[finished_time_steps, col_name] = (
                                float("{:.3e}".format(basforce[dof - 1]))
                            )

                # update adaptive factor
                factor_increment = min(max_factor_increment, desired_iter / num_iter)

                factor = factor * factor_increment
                if factor > max_factor:
                    factor = max_factor
                if factor > old_factor:
                    print(
                        f"Increasing increment factor due to faster convergence. Factor = {factor}"
                    )

                old_factor = factor

                finished_time_steps += 1

            else:
                # update adaptive factor
                factor_increment = max(min_factor_increment, desired_iter / max_iter)
                factor = factor * factor_increment
                print(
                    f"Reducing increment factor due to non convergence. Factor = {factor}"
                )
                if factor < min_factor:
                    print(
                        f"ERROR: current factor is less then the minimum allowed ({factor} < {min_factor})"
                    )
                    print(f"ERROR: the analysis did not converge")
                    keep_doing = False


def calculate_beta(a, b):
    b_div_a = a / b
    if b_div_a <= 1.5:
        beta = 0.141 + (0.196 - 0.141) * (b_div_a - 1.0) / (1.5 - 1.0)
    elif b_div_a <= 2.0 and b_div_a > 1.5:
        beta = 0.196 + (0.229 - 0.196) * (b_div_a - 1.5) / (2.0 - 1.5)
    elif b_div_a <= 2.5 and b_div_a > 2.0:
        beta = 0.229 + (0.249 - 0.229) * (b_div_a - 2.0) / (2.5 - 2.0)
    elif b_div_a <= 3.0 and b_div_a > 2.5:
        beta = 0.249 + (0.263 - 0.249) * (b_div_a - 2.5) / (3.0 - 2.5)
    elif b_div_a <= 4.0 and b_div_a > 3.0:
        beta = 0.263 + (0.281 - 0.263) * (b_div_a - 3.0) / (4.0 - 3.0)
    elif b_div_a <= 5.0 and b_div_a > 4.0:
        beta = 0.281 + (0.291 - 0.281) * (b_div_a - 4.0) / (5.0 - 4.0)
    elif b_div_a <= 6.0 and b_div_a > 5.0:
        beta = 0.291 + (0.299 - 0.291) * (b_div_a - 5.0) / (6.0 - 5.0)
    elif b_div_a <= 10.0 and b_div_a > 6.0:
        beta = 0.299 + (0.312 - 0.299) * (b_div_a - 6.0) / (10.0 - 6.0)
    else:
        beta = 0.333
    return beta


def get_lambda(vd_alpha):
    """
    use FEMA table
    """
    if vd_alpha <= 0.1:
        vd_lambda = 3.9
    elif vd_alpha <= 0.15 and vd_alpha > 0.1:
        vd_lambda = (3.8 - 3.9) / (0.15 - 0.1) * (vd_alpha - 0.1) + 3.9
    elif vd_alpha <= 0.2 and vd_alpha > 0.15:
        vd_lambda = 3.8
    elif vd_alpha <= 0.25 and vd_alpha > 0.2:
        vd_lambda = (3.7 - 3.8) / (0.25 - 0.2) * (vd_alpha - 0.2) + 3.8
    elif vd_alpha <= 0.3 and vd_alpha > 0.25:
        vd_lambda = 3.7
    elif vd_alpha <= 0.35 and vd_alpha > 0.3:
        vd_lambda = (3.6 - 3.7) / (0.35 - 0.3) * (vd_alpha - 0.3) + 3.7
    elif vd_alpha <= 0.4 and vd_alpha > 0.35:
        vd_lambda = 3.6
    elif vd_alpha <= 0.45 and vd_alpha > 0.4:
        vd_lambda = (3.5 - 3.6) / (0.45 - 0.4) * (vd_alpha - 0.4) + 3.6
    elif vd_alpha <= 0.55 and vd_alpha > 0.45:
        vd_lambda = 3.5
    elif vd_alpha <= 0.6 and vd_alpha > 0.55:
        vd_lambda = (3.4 - 3.5) / (0.6 - 0.55) * (vd_alpha - 0.55) + 3.5
    elif vd_alpha <= 0.65 and vd_alpha > 0.6:
        vd_lambda = 3.4
    elif vd_alpha <= 0.7 and vd_alpha > 0.65:
        vd_lambda = (3.3 - 3.4) / (0.7 - 0.65) * (vd_alpha - 0.65) + 3.4
    elif vd_alpha <= 0.8 and vd_alpha > 0.7:
        vd_lambda = 3.3
    elif vd_alpha <= 0.85 and vd_alpha > 0.8:
        vd_lambda = (3.2 - 3.3) / (0.85 - 0.8) * (vd_alpha - 0.8) + 3.3
    elif vd_alpha <= 0.95 and vd_alpha > 0.85:
        vd_lambda = 3.2
    elif vd_alpha <= 1.0 and vd_alpha > 0.95:
        vd_lambda = (3.1 - 3.2) / (1.0 - 0.95) * (vd_alpha - 0.95) + 3.2
    else:
        raise Exception("alpha too large!")

    return vd_lambda


def iterate_Teff_Dd(k2, Qd, total_mass, damping_ratio):
    keep_iterate = True
    Sds = 0.6  # Taipei zone 3
    T0d = 1.05  # Taipei zone 3
    g = 980.665
    # first guess keff = (k1+k2)/2
    k1 = calculate_k1(k2, Qd)
    keff = (k1 + k2) / 2
    Teff = 2 * np.pi * (total_mass / keff) ** (1 / 2)
    Sad = get_Sad(Teff, Sds, T0d)
    Dd_1 = Qd / (keff - k2)

    while keep_iterate == True:
        keff = (Qd + k2 * Dd_1) / Dd_1
        Teff = 2 * np.pi * (total_mass / keff) ** (1 / 2)
        damping_ratio_eff = (
            4 * Qd * (Dd_1 - 1) / 2 / np.pi / keff / (Dd_1**2) + damping_ratio
        )
        Sad = get_Sad(Teff, Sds, T0d)
        b = get_b(Teff, T0d, damping_ratio_eff)
        Dd_2 = g * Sad * (Teff**2) / 4 / (np.pi**2) / b
        # print(f'Sad:{Sad}')
        # print(f'Dd_1:{Dd_1},Dd_2:{Dd_2}')

        Dd_error = abs(Dd_2 - Dd_1) / Dd_2
        if Dd_error >= 10 ** (-6):
            Dd_1 = Dd_2
        else:
            keep_iterate = False

    return Teff, Dd_2


def get_Sad(T, Sds, T0d):
    if T <= T0d * 0.2:
        Sad = Sds * (0.4 + 3 * T / T0d)
    elif T > T0d * 0.2 and T <= T0d:
        Sad = Sds
    elif T > T0d:
        Sad = Sds * T0d / T

    return Sad


def get_b(T, T0d, damping_ratio):
    if T <= T0d:
        if damping_ratio <= 0.02:
            b = 0.80
        elif damping_ratio <= 0.05 and damping_ratio > 0.02:
            b = (1.0 - 0.8) / (0.05 - 0.02) * (damping_ratio - 0.02) + 0.8
        elif damping_ratio <= 0.1 and damping_ratio > 0.05:
            b = (1.33 - 1.0) / (0.1 - 0.05) * (damping_ratio - 0.05) + 1.0
        elif damping_ratio <= 0.2 and damping_ratio > 0.1:
            b = (1.60 - 1.33) / (0.2 - 0.1) * (damping_ratio - 0.1) + 1.33
        elif damping_ratio <= 0.3 and damping_ratio > 0.2:
            b = (1.79 - 1.60) / (0.3 - 0.2) * (damping_ratio - 0.2) + 1.60
        elif damping_ratio <= 0.4 and damping_ratio > 0.3:
            b = (1.87 - 1.79) / (0.4 - 0.3) * (damping_ratio - 0.3) + 1.79
        elif damping_ratio <= 0.5 and damping_ratio > 0.4:
            b = (1.93 - 1.87) / (0.5 - 0.4) * (damping_ratio - 0.4) + 1.87
        else:
            b = 1.93
    else:
        if damping_ratio <= 0.02:
            b = 0.80
        elif damping_ratio <= 0.05 and damping_ratio > 0.02:
            b = (1.0 - 0.8) / (0.05 - 0.02) * (damping_ratio - 0.02) + 0.8
        elif damping_ratio <= 0.1 and damping_ratio > 0.05:
            b = (1.25 - 1.0) / (0.1 - 0.05) * (damping_ratio - 0.05) + 1.0
        elif damping_ratio <= 0.2 and damping_ratio > 0.1:
            b = (1.50 - 1.25) / (0.2 - 0.1) * (damping_ratio - 0.1) + 1.25
        elif damping_ratio <= 0.3 and damping_ratio > 0.2:
            b = (1.63 - 1.50) / (0.3 - 0.2) * (damping_ratio - 0.2) + 1.50
        elif damping_ratio <= 0.4 and damping_ratio > 0.3:
            b = (1.70 - 1.63) / (0.4 - 0.3) * (damping_ratio - 0.3) + 1.63
        elif damping_ratio <= 0.5 and damping_ratio > 0.4:
            b = (1.75 - 1.70) / (0.5 - 0.4) * (damping_ratio - 0.4) + 1.70
        else:
            b = 1.75
    return b


def check_file(file_path, node_tags, dofs):
    if os.path.exists(file_path) == True:
        os.remove(file_path)

    add_row_path = file_path.replace(".txt", "_row.txt")
    add_row = "Time "
    for node in node_tags:
        for dof in dofs:
            name = str(node)
            add_row = add_row + f"{name}dof{dof} "

    with open(add_row_path, "w") as file:
        file.write(add_row)


def calculate_k1(k2, Qd):
    k1_1 = 10 * k2
    Fy = k2 * 1 + Qd  # Fy = k2*Dy+Qd, Dy=1cm
    k1_2 = Fy / 1  # k1 = Fy/Dy, Dy = 1cm
    k1 = max(k1_1, k1_2)
    return k1
