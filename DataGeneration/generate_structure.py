import numpy as np
import random
import os
import shutil
import random
import json
from design_space import *


def decide_Structure_frame(
    story_list,
    bay_list,
    span_lengths_list,
    fc_dict,
    column_size_dict,
    column_reinforcement_ratio_dict,
    beam_size_dict,
    beam_reinforcement_ratio_dict,
    tar_dir,
    case,
    total_num,
    num,
    sampling_method,
):
    """

    decide the Structure frame

    1. x_grid
    2. y_grid
    3. z_grid
    4. fc_case
    5. beam_size_case
    6. column_size_case
    7. beam_reinforcement_ratio
    8. column_reinforcement_ratio

    """
    # get story number
    storys = random.choice(story_list)
    z_grid = [0, 450]
    z_grid += [(450 + story * 340) for story in range(1, storys)]

    # number of bays x and y
    x_span_num = random.choice(bay_list)
    y_span_num = random.choice(bay_list)

    # span length x and y
    x_span_length = random.choice(span_lengths_list)
    y_span_length = random.choice(span_lengths_list)

    # grid x and y
    x_grid = [0]
    x_grid += [num * x_span_length for num in range(1, x_span_num + 1)]
    y_grid = [0]
    y_grid += [num * y_span_length for num in range(1, y_span_num + 1)]

    # --------------------------------not finished
    # fc'
    fc_choices = fc_dict[case]
    fc = {}
    most_value = 10 ** (
        9
    )  # set numbers to make sure lower floor has larger value than higher floors
    for story in range(len(z_grid)):
        story_name = str(story + 1) + "F"
        for i in range(len(fc_choices)):
            if fc_choices[i][0] == story_name:
                fc_pick = random.choice(fc_choices[i][1])
                fc[story_name] = fc_pick
        if most_value < int(fc_pick):
            fc[story_name] = most_value
        elif most_value >= int(fc_pick):
            most_value = int(fc_pick)

    # print(fc)

    # beam size
    # x beam
    # from top to bottom
    if sampling_method == "random":
        beam_size_choices = beam_size_dict[case]
        x_beam_size = {}
        least_value = [
            0,
            0,
        ]  # record numbers to make sure lower floor has larger value than higher floors
        for story in range(len(z_grid) - 1, 0, -1):
            # for story in range(len(z_grid)-1,-1,-1):
            story_name = str(story + 1) + "F"
            for i in range(len(beam_size_choices)):
                if beam_size_choices[i][0] == story_name:
                    beam_size_pick = random.choice(beam_size_choices[i][1])
                    x_beam_size[story_name] = beam_size_pick
            area = int(beam_size_pick[0]) * int(beam_size_pick[1])
            least_area = int(least_value[0]) * int(least_value[1])
            if least_area > area:
                x_beam_size[story_name] = least_value
            elif least_area <= area:
                least_value = beam_size_pick

        # print(x_beam_size)

        # y beam
        beam_size_choices = beam_size_dict[case]
        y_beam_size = {}
        least_value = [
            0,
            0,
        ]  # record numbers to make sure lower floor has larger value than higher floors
        for story in range(len(z_grid) - 1, 0, -1):
            # for story in range(len(z_grid)-1,-1,-1):
            story_name = str(story + 1) + "F"
            for i in range(len(beam_size_choices)):
                if beam_size_choices[i][0] == story_name:
                    beam_size_pick = random.choice(beam_size_choices[i][1])
                    y_beam_size[story_name] = beam_size_pick
            area = int(beam_size_pick[0]) * int(beam_size_pick[1])
            least_area = int(least_value[0]) * int(least_value[1])
            if least_area > area:
                y_beam_size[story_name] = least_value
            elif least_area <= area:
                least_value = beam_size_pick

        # print(y_beam_size)

        # column size
        # outer column
        column_size_choices = column_size_dict[case]
        outer_column_size = {}
        most_value = [
            200,
            200,
        ]  # record numbers to make sure lower floor has larger value than higher floors
        for story in range(len(z_grid) - 1):
            story_name = str(story + 1) + "F"
            for i in range(len(column_size_choices)):
                if column_size_choices[i][0] == story_name:
                    column_size_pick = random.choice(column_size_choices[i][1])
                    outer_column_size[story_name] = column_size_pick
            area = int(column_size_pick[0]) * int(column_size_pick[1])
            most_area = int(most_value[0]) * int(most_value[1])
            if most_area < area:
                outer_column_size[story_name] = most_value
            elif most_area >= area:
                most_value = column_size_pick

        # print(outer_column_size)

        # inner column
        column_size_choices = column_size_dict[case]
        inner_column_size = {}
        most_value = [
            200,
            200,
        ]  # record numbers to make sure lower floor has larger value than higher floors
        for story in range(len(z_grid) - 1):
            story_name = str(story + 1) + "F"
            for i in range(len(column_size_choices)):
                if column_size_choices[i][0] == story_name:
                    column_size_pick = random.choice(column_size_choices[i][1])
                    inner_column_size[story_name] = column_size_pick
            area = int(column_size_pick[0]) * int(column_size_pick[1])
            most_area = int(most_value[0]) * int(most_value[1])
            if most_area < area:
                inner_column_size[story_name] = most_value
            elif most_area >= area:
                most_value = column_size_pick

        # print(inner_column_size)

    elif sampling_method == "uniform":
        beam_size_choices = beam_size_dict[case]
        top_beam_size_num = len(beam_size_dict[case][0][1])
        bot_beam_size_num = len(beam_size_dict[case][-1][1])
        total_case_num = top_beam_size_num * bot_beam_size_num
        remainder_x = int(num % total_case_num)
        bot_case = int(remainder_x // top_beam_size_num)
        top_case = int(remainder_x - top_beam_size_num * bot_case)

        # print(top_case,bot_case)
        max_value = beam_size_dict[case][-1][1][bot_case]
        min_value = beam_size_dict[case][0][1][top_case]

        # print(min_value)
        # print(max_value)
        x_beam_size = {}
        for story in range(len(z_grid) - 1, 0, -1):
            # for story in range(len(z_grid)-1,-1,-1):
            story_name = str(story + 1) + "F"
            if story == len(z_grid) - 1:
                x_beam_size[story_name] = min_value
            elif story == 1:
                x_beam_size[story_name] = max_value
            else:
                for i in range(len(beam_size_choices)):

                    if beam_size_choices[i][0] == story_name:
                        beam_size_pick = random.choice(beam_size_choices[i][1])
                        x_beam_size[story_name] = beam_size_pick
                        area = int(beam_size_pick[0]) * int(beam_size_pick[1])
                        min_area = int(min_value[0]) * int(min_value[1])
                        max_area = int(max_value[0]) * int(max_value[1])
                        if min_area > area:
                            x_beam_size[story_name] = min_value
                        elif min_area <= area:
                            min_value = beam_size_pick
                        area2 = x_beam_size[story_name][0] * x_beam_size[story_name][1]
                        if max_area < area2:
                            x_beam_size[story_name] = max_value
        # print(x_beam_size)

        # y beam
        cost = int(num % total_case_num)
        beam_size_choices = beam_size_dict[case]
        remainder_y = total_case_num - remainder_x - cost - 1
        if remainder_y < 0:
            remainder_y += total_case_num
        bot_case = int(remainder_y // top_beam_size_num)
        top_case = int(remainder_y - top_beam_size_num * bot_case)

        max_value = beam_size_dict[case][-1][1][bot_case]
        min_value = beam_size_dict[case][0][1][top_case]

        # print(top_case,bot_case)
        # print(min_value)
        # print(max_value)
        y_beam_size = {}
        for story in range(len(z_grid) - 1, 0, -1):
            # for story in range(len(z_grid)-1,-1,-1):
            story_name = str(story + 1) + "F"
            if story == len(z_grid) - 1:
                y_beam_size[story_name] = min_value
            elif story == 1:
                y_beam_size[story_name] = max_value
            else:
                for i in range(len(beam_size_choices)):

                    if beam_size_choices[i][0] == story_name:
                        beam_size_pick = random.choice(beam_size_choices[i][1])
                        y_beam_size[story_name] = beam_size_pick

                        area = int(beam_size_pick[0]) * int(beam_size_pick[1])
                        min_area = int(min_value[0]) * int(min_value[1])
                        max_area = int(max_value[0]) * int(max_value[1])
                        if min_area > area:
                            y_beam_size[story_name] = min_value
                        elif min_area <= area:
                            min_value = beam_size_pick
                        area2 = y_beam_size[story_name][0] * y_beam_size[story_name][1]
                        if max_area < area2:
                            y_beam_size[story_name] = max_value

        # print(y_beam_size)

        # column size
        # outer column
        top_col_size_num = len(column_size_dict[case][0][1])
        bot_col_size_num = len(column_size_dict[case][-1][1])
        total_case_num = top_col_size_num * bot_col_size_num
        remainder_zo = int(num % total_case_num)
        bot_case = int(remainder_zo // top_col_size_num)
        top_case = int(remainder_zo - top_col_size_num * bot_case)

        max_value = column_size_dict[case][-1][1][bot_case]
        min_value = column_size_dict[case][0][1][top_case]

        # print(top_case,bot_case)
        # print(min_value)
        # print(max_value)

        column_size_choices = column_size_dict[case]
        outer_column_size = {}
        for story in range(len(z_grid) - 1):
            story_name = str(story + 1) + "F"
            if story == 0:
                outer_column_size[story_name] = max_value
            elif story == len(z_grid) - 2:
                outer_column_size[story_name] = min_value
            else:
                for i in range(len(column_size_choices)):
                    if column_size_choices[i][0] == story_name:
                        column_size_pick = random.choice(column_size_choices[i][1])
                        outer_column_size[story_name] = column_size_pick
                        area = int(column_size_pick[0]) * int(column_size_pick[1])
                        max_area = int(max_value[0]) * int(max_value[1])
                        min_area = int(min_value[0]) * int(min_value[1])
                        if max_area < area:
                            outer_column_size[story_name] = max_value
                        elif max_area >= area:
                            max_value = column_size_pick
                        area2 = (
                            outer_column_size[story_name][0]
                            * outer_column_size[story_name][1]
                        )
                        if min_area > area2:
                            outer_column_size[story_name] = min_value

        # print(outer_column_size)

        # inner column
        cost = int(num % total_case_num)
        remainder_zi = total_case_num - remainder_zo - cost - 1
        if remainder_zi < 0:
            remainder_zi += total_case_num
        bot_case = int(remainder_zi // top_col_size_num)
        top_case = int(remainder_zi - top_col_size_num * bot_case)
        print(
            f"remainder_zi:{remainder_zi},top_col_size_num:{top_col_size_num},bot_case:{bot_case}"
        )
        print(f"bot_case:{bot_case},top_case:{top_case}")

        max_value = column_size_dict[case][-1][1][bot_case]
        min_value = column_size_dict[case][0][1][top_case]

        # print(top_case,bot_case)
        # print(min_value)
        # print(max_value)

        column_size_choices = column_size_dict[case]
        inner_column_size = {}

        for story in range(len(z_grid) - 1):
            story_name = str(story + 1) + "F"
            if story == 0:
                inner_column_size[story_name] = max_value
            elif story == len(z_grid) - 2:
                inner_column_size[story_name] = min_value
            else:
                for i in range(len(column_size_choices)):
                    if column_size_choices[i][0] == story_name:
                        column_size_pick = random.choice(column_size_choices[i][1])
                        inner_column_size[story_name] = column_size_pick
                        area = int(column_size_pick[0]) * int(column_size_pick[1])
                        max_area = int(max_value[0]) * int(max_value[1])
                        min_area = int(min_value[0]) * int(min_value[1])
                        if max_area < area:
                            inner_column_size[story_name] = max_value
                        elif max_area >= area:
                            max_value = column_size_pick
                        area2 = (
                            inner_column_size[story_name][0]
                            * inner_column_size[story_name][1]
                        )
                        if min_area > area2:
                            inner_column_size[story_name] = min_value

        # print(inner_column_size)

    # # beam reinforcement ratio
    # x beam
    beam_r_ratio_choices = beam_reinforcement_ratio_dict[case]
    x_beam_r_ratio = {}
    most_value = [
        5,
        5,
    ]  # record numbers to make sure lower floor has larger value than higher floors
    for story in range(len(z_grid)):
        story_name = str(story + 1) + "F"
        for i in range(len(beam_r_ratio_choices)):
            if beam_r_ratio_choices[i][0] == story_name:
                beam_r_ratio_pick = random.choice(beam_r_ratio_choices[i][1])
                x_beam_r_ratio[story_name] = beam_r_ratio_pick

                area = float(beam_r_ratio_pick[0]) * float(beam_r_ratio_pick[1])
                most_area = float(most_value[0]) * float(most_value[1])
                if most_area < area:
                    x_beam_r_ratio[story_name] = most_value
                elif most_area > area:
                    most_value = beam_r_ratio_pick

    # print(x_beam_r_ratio)

    # y beam
    beam_r_ratio_choices = beam_reinforcement_ratio_dict[case]
    y_beam_r_ratio = {}
    most_value = [
        5,
        5,
    ]  # record numbers to make sure lower floor has larger value than higher floors
    for story in range(len(z_grid)):
        story_name = str(story + 1) + "F"
        for i in range(len(beam_r_ratio_choices)):
            if beam_r_ratio_choices[i][0] == story_name:
                beam_r_ratio_pick = random.choice(beam_r_ratio_choices[i][1])
                y_beam_r_ratio[story_name] = beam_r_ratio_pick
                area = float(beam_r_ratio_pick[0]) * float(beam_r_ratio_pick[1])
                most_area = float(most_value[0]) * float(most_value[1])
                if most_area < area:
                    y_beam_r_ratio[story_name] = most_value
                elif most_area > area:
                    most_value = beam_r_ratio_pick

    # print(y_beam_r_ratio)

    # # column reinforcement ratio
    # outer column
    column_r_ratio_choices = column_reinforcement_ratio_dict[case]
    out_column_r_ratio = {}
    most_value = (
        5  # record numbers to make sure lower floor has larger value than higher floors
    )
    for story in range(len(z_grid) - 1):
        story_name = str(story + 1) + "F"
        for i in range(len(column_r_ratio_choices)):
            if column_r_ratio_choices[i][0] == story_name:
                column_r_ratio_pick = random.choice(column_r_ratio_choices[i][1])
                out_column_r_ratio[story_name] = column_r_ratio_pick

                if most_value < column_r_ratio_pick:
                    out_column_r_ratio[story_name] = most_value
                elif most_value > column_r_ratio_pick:
                    most_value = column_r_ratio_pick

    # print(out_column_r_ratio)

    # inner column
    column_r_ratio_choices = column_reinforcement_ratio_dict[case]
    inn_column_r_ratio = {}
    most_value = (
        5  # record numbers to make sure lower floor has larger value than higher floors
    )
    for story in range(len(z_grid) - 1):
        story_name = str(story + 1) + "F"
        for i in range(len(column_r_ratio_choices)):
            if column_r_ratio_choices[i][0] == story_name:
                column_r_ratio_pick = random.choice(column_r_ratio_choices[i][1])
                inn_column_r_ratio[story_name] = column_r_ratio_pick

                if most_value < column_r_ratio_pick:
                    inn_column_r_ratio[story_name] = most_value
                elif most_value > column_r_ratio_pick:
                    most_value = column_r_ratio_pick

    # print(inn_column_r_ratio)

    # write into txt file for all details
    section_folder = tar_dir + "/Section"
    if os.path.exists(section_folder) == False:
        os.mkdir(section_folder)

    Structure_folder = tar_dir + "/Structure"
    if os.path.exists(Structure_folder) == False:
        os.mkdir(Structure_folder)

    x_grid_file_path = Structure_folder + "/x_grid.txt"
    with open(x_grid_file_path, "w") as f:
        for i in x_grid:
            f.write(f"{i} ")
    y_grid_file_path = Structure_folder + "/y_grid.txt"
    with open(y_grid_file_path, "w") as f:
        for i in y_grid:
            f.write(f"{i} ")
    z_grid_file_path = Structure_folder + "/z_grid.txt"
    with open(z_grid_file_path, "w") as f:
        for i in z_grid:
            f.write(f"{i} ")

    out_column_size_file_path = section_folder + "/out_column_size.txt"
    with open(out_column_size_file_path, "w") as f:
        f.write(json.dumps(outer_column_size))

    inn_column_size_file_path = section_folder + "/inn_column_size.txt"
    with open(inn_column_size_file_path, "w") as f:
        f.write(json.dumps(inner_column_size))

    out_column_r_ratio_file_path = section_folder + "/out_column_r_ratio.txt"
    with open(out_column_r_ratio_file_path, "w") as f:
        f.write(json.dumps(out_column_r_ratio))

    inn_column_r_ratio_file_path = section_folder + "/inn_column_r_ratio.txt"
    with open(inn_column_r_ratio_file_path, "w") as f:
        f.write(json.dumps(inn_column_r_ratio))

    x_beam_size_file_path = section_folder + "/x_beam_size.txt"
    with open(x_beam_size_file_path, "w") as f:
        f.write(json.dumps(x_beam_size))

    y_beam_size_file_path = section_folder + "/y_beam_size.txt"
    with open(y_beam_size_file_path, "w") as f:
        f.write(json.dumps(y_beam_size))

    x_beam_r_ratio_file_path = section_folder + "/x_beam_r_ratio.txt"
    with open(x_beam_r_ratio_file_path, "w") as f:
        f.write(json.dumps(x_beam_r_ratio))

    y_beam_r_ratio_file_path = section_folder + "/y_beam_r_ratio.txt"
    with open(y_beam_r_ratio_file_path, "w") as f:
        f.write(json.dumps(y_beam_r_ratio))

    fc_file_path = section_folder + "/fc.txt"
    with open(fc_file_path, "w") as f:
        f.write(json.dumps(fc))

    return (
        x_grid,
        y_grid,
        z_grid,
        fc,
        x_beam_size,
        y_beam_size,
        outer_column_size,
        inner_column_size,
        x_beam_r_ratio,
        y_beam_r_ratio,
        out_column_r_ratio,
        inn_column_r_ratio,
    )


def generate_Structure_frame(
    x_grid: list,
    y_grid: list,
    z_grid: list,
    tar_dir: str,
    end_2_ph_per=5,
    col_ph_per=1 / 4,
):
    """

    generate Structure frame

    1. node_dict {node_name:[x,y,z]}
    2. plastic_hinge_node_dict {node_ph_name:[OpenSees_node_tag,x,y,z]}  #only write at OpenSees model
    3. master_node_dict {node_name:[x,y,z]}
    4. x_beam_dict {beam_name:[x1,y1,z1,x2,y2,z2]}
    5. y_beam_dict {beam_name:[x1,y1,z1,x2,y2,z2]}
    6. column_dict {column_name:[x1,y1,z1,x2,y2,z2]}
    7. x_beam_with_ph_dict {beam_ph_name:[OpenSees_element_tag,OpenSees_node_tag1,OpenSees_node_tag2]}
    8. y_beam_with_ph_dict {beam_ph_name:[OpenSees_element_tag,OpenSees_node_tag1,OpenSees_node_tag2]}
    9. column_with_ph_dict {column_ph_name:[OpenSees_element_tag,OpenSees_node_tag1,OpenSees_node_tag2]}

    naming strategy

    node_name = N_{Floor}_{x grid num:01d}_{y grid num:01d}
    master_node_name = M_{Floor}
    node_ph_name = N_{Floor}_{x grid num:01d}_{y grid num:01d}_{000((represent the ph))}
    x_beam_name = B_{Floor}_{x1 grid num:01d}_{y1 grid num:01d}_{x2 grid num:01d}_{y2 grid num:01d}
    y_beam_name = B_{Floor}_{x1 grid num:01d}_{y1 grid num:01d}_{x2 grid num:01d}_{y2 grid num:01d}
    column_name = C_{Floor}_{x grid num:01d}_{y grid num:01d}
    x_beam_ph_name = B_{Floor}_{x1 grid num:01d}_{y1 grid num:01d}_{x2 grid num:01d}_{y2 grid num:01d}_{num:01d}
    y_beam_ph_name = B_{Floor}_{x1 grid num:01d}_{y1 grid num:01d}_{x2 grid num:01d}_{y2 grid num:01d}_{num:01d}
    column_ph_name = C_{Floor}_{x grid num:01d}_{y grid num:01d}_{num:01d}
    beam tag  = 8{floor:02d}{x grid num:01d}{y grid num:01d}{100:03d(represent xb(100) yb(010) or c(001))}{1:01d(represent the number of parts: 1(beam),2(hinge),3(baem),4(hinge),5(beam))}
    column tag starts with '9'

    """
    node_dict = {}
    plastic_hinge_node_dict = {}
    floor_node_dict = {}
    master_node_dict = {}
    x_beam_dict = {}
    y_beam_dict = {}
    inner_column_dict = {}
    outer_column_dict = {}
    x_beam_with_ph_dict = {}
    y_beam_with_ph_dict = {}
    inner_column_with_ph_dict = {}
    outer_column_with_ph_dict = {}

    x_max = max(x_grid)
    y_max = max(y_grid)
    total_story = len(z_grid) - 1

    # -----------------generate ph model frame-------------

    for story_num in range(1, len(z_grid) + 1):
        height = z_grid[story_num - 1]
        for x_num in range(len(x_grid)):
            x = x_grid[x_num]
            for y_num in range(len(y_grid)):
                y = y_grid[y_num]

                # write Structure frame nodes
                node_ph_name_000 = f"N_{story_num}_{x_num}_{y_num}_000"
                current_node_tag = f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                plastic_hinge_node_dict[node_ph_name_000] = [
                    current_node_tag,
                    x,
                    y,
                    height,
                ]
                floor_node_dict[node_ph_name_000] = [current_node_tag]

                if x_num != 0 and story_num != 1:

                    # write x beams and hinges nodes
                    former_x = x_grid[x_num - 1]
                    x_length = x - former_x
                    # x beams left end hinges nodes
                    first_x_location = 0
                    first_x_1_name = f"N_{story_num}_{x_num}_{y_num}_100"
                    first_x_1_tag = f"{story_num}{int(x_num):01d}{int(y_num):01d}100"
                    first_x = former_x + first_x_location
                    plastic_hinge_node_dict[first_x_1_name] = [
                        first_x_1_tag,
                        first_x,
                        y,
                        height,
                    ]
                    floor_node_dict[first_x_1_name] = [first_x_1_tag]

                    # x beams right end hinges nodes
                    second_x_location = x_length
                    second_x_1_name = f"N_{story_num}_{x_num}_{y_num}_200"
                    second_x_1_tag = f"{story_num}{int(x_num):01d}{int(y_num):01d}200"
                    second_x = former_x + second_x_location
                    plastic_hinge_node_dict[second_x_1_name] = [
                        second_x_1_tag,
                        second_x,
                        y,
                        height,
                    ]
                    floor_node_dict[second_x_1_name] = [second_x_1_tag]

                    # write the 5 parts of an x beam
                    # 1001(hinge)
                    former_x_node_tag = (
                        f"{story_num}{int(x_num)-1:01d}{int(y_num):01d}000"
                    )
                    x_beam_1_name = f"B_{story_num}_{x_num-1}_{y_num}_{x_num}_{y_num}_1"
                    x_beam_1_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}1001"
                    )
                    x_beam_with_ph_dict[x_beam_1_name] = [
                        x_beam_1_tag,
                        former_x_node_tag,
                        first_x_1_tag,
                    ]
                    # 1002(beam)
                    x_beam_2_name = f"B_{story_num}_{x_num-1}_{y_num}_{x_num}_{y_num}_2"
                    x_beam_2_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}1002"
                    )
                    x_beam_with_ph_dict[x_beam_2_name] = [
                        x_beam_2_tag,
                        first_x_1_tag,
                        second_x_1_tag,
                    ]
                    # 1003(hinge)
                    current_x_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                    )
                    x_beam_3_name = f"B_{story_num}_{x_num-1}_{y_num}_{x_num}_{y_num}_3"
                    x_beam_3_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}1003"
                    )
                    x_beam_with_ph_dict[x_beam_3_name] = [
                        x_beam_3_tag,
                        second_x_1_tag,
                        current_x_node_tag,
                    ]

                # write y beams and hinges nodes
                if y_num != 0 and story_num != 1:

                    # write y beams and hinges nodes
                    former_y = y_grid[y_num - 1]
                    y_length = y - former_y
                    # y beams left end hinges nodes
                    first_y_location = 0
                    first_y_1_name = f"N_{story_num}_{x_num}_{y_num}_010"
                    first_y_1_tag = f"{story_num}{int(x_num):01d}{int(y_num):01d}011"
                    first_y = former_y + first_y_location
                    plastic_hinge_node_dict[first_y_1_name] = [
                        first_y_1_tag,
                        x,
                        first_y,
                        height,
                    ]
                    floor_node_dict[first_y_1_name] = [first_y_1_tag]

                    # y beams right end hinges nodes
                    second_y_location = y_length
                    second_y_1_name = f"N_{story_num}_{x_num}_{y_num}_020"
                    second_y_1_tag = f"{story_num}{int(x_num):01d}{int(y_num):01d}020"
                    second_y = former_y + second_y_location
                    plastic_hinge_node_dict[second_y_1_name] = [
                        second_y_1_tag,
                        x,
                        second_y,
                        height,
                    ]
                    floor_node_dict[second_y_1_name] = [second_y_1_tag]

                    # write the 5 parts of an y beam
                    # 0101 plastic hinge
                    former_y_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num)-1:01d}000"
                    )
                    y_beam_1_name = f"B_{story_num}_{x_num}_{y_num-1}_{x_num}_{y_num}_1"
                    y_beam_1_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}0101"
                    )
                    y_beam_with_ph_dict[y_beam_1_name] = [
                        y_beam_1_tag,
                        former_y_node_tag,
                        first_y_1_tag,
                    ]
                    # 0102 beam
                    y_beam_2_name = f"B_{story_num}_{x_num}_{y_num-1}_{x_num}_{y_num}_2"
                    y_beam_2_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}0102"
                    )
                    y_beam_with_ph_dict[y_beam_2_name] = [
                        y_beam_2_tag,
                        first_y_1_tag,
                        second_y_1_tag,
                    ]
                    # 0103 hinge
                    current_y_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                    )
                    y_beam_3_name = f"B_{story_num}_{x_num}_{y_num-1}_{x_num}_{y_num}_3"
                    y_beam_3_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}0103"
                    )
                    y_beam_with_ph_dict[y_beam_3_name] = [
                        y_beam_3_tag,
                        second_y_1_tag,
                        current_y_node_tag,
                    ]

                # write columns and hinges nodes
                hinges_floor = col_ph_per * total_story
                if story_num != 1 and story_num <= hinges_floor + 1:
                    former_story = story_num - 2
                    # write columns and hinges nodes
                    former_height = z_grid[former_story]
                    z_length = height - former_height
                    # separate inner and outer
                    if (
                        x_num == len(x_grid) - 1
                        or x_num == 0
                        or y_num == len(y_grid) - 1
                        or y_num == 0
                    ):
                        # columns top end hinges nodes
                        first_z_location = 0
                        first_z_1_name = f"N_{story_num}_{x_num}_{y_num}_001"
                        first_z_1_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}001"
                        )
                        first_z = former_height + first_z_location
                        plastic_hinge_node_dict[first_z_1_name] = [
                            first_z_1_tag,
                            x,
                            y,
                            first_z,
                        ]
                        # columns bottom end hinges nodes
                        second_z_location = z_length
                        second_z_1_name = f"N_{story_num}_{x_num}_{y_num}_002"
                        second_z_1_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}002"
                        )
                        second_z = former_height + second_z_location
                        plastic_hinge_node_dict[second_z_1_name] = [
                            second_z_1_tag,
                            x,
                            y,
                            second_z,
                        ]

                        # write the 5 parts of an column
                        # 0011 plastic hinge
                        former_z_node_tag = (
                            f"{story_num-1}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_1_name = f"C_{story_num-1}_{x_num}_{y_num}_1"
                        column_1_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0011"
                        outer_column_with_ph_dict[column_1_name] = [
                            column_1_tag,
                            former_z_node_tag,
                            first_z_1_tag,
                        ]
                        # 0012 column
                        column_2_name = f"C_{story_num-1}_{x_num}_{y_num}_2"
                        column_2_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0012"
                        outer_column_with_ph_dict[column_2_name] = [
                            column_2_tag,
                            first_z_1_tag,
                            second_z_1_tag,
                        ]
                        # 0013 plastic hinges
                        current_z_node_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_3_name = f"C_{story_num-1}_{x_num}_{y_num}_3"
                        column_3_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0013"
                        outer_column_with_ph_dict[column_3_name] = [
                            column_3_tag,
                            second_z_1_tag,
                            current_z_node_tag,
                        ]

                    else:
                        # columns top end hinges nodes
                        first_z_location = 0
                        first_z_1_name = f"N_{story_num}_{x_num}_{y_num}_001"
                        first_z_1_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}001"
                        )
                        first_z = former_height + first_z_location
                        plastic_hinge_node_dict[first_z_1_name] = [
                            first_z_1_tag,
                            x,
                            y,
                            first_z,
                        ]

                        # columns bottom end hinges nodes
                        second_z_location = z_length
                        second_z_1_name = f"N_{story_num}_{x_num}_{y_num}_002"
                        second_z_1_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}002"
                        )
                        second_z = former_height + second_z_location
                        plastic_hinge_node_dict[second_z_1_name] = [
                            second_z_1_tag,
                            x,
                            y,
                            second_z,
                        ]

                        # write the 5 parts of an column
                        # 0011 hinge
                        former_z_node_tag = (
                            f"{story_num-1}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_1_name = f"C_{story_num-1}_{x_num}_{y_num}_1"
                        column_1_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0011"
                        inner_column_with_ph_dict[column_1_name] = [
                            column_1_tag,
                            former_z_node_tag,
                            first_z_1_tag,
                        ]
                        # 0012 column
                        column_2_name = f"C_{story_num-1}_{x_num}_{y_num}_2"
                        column_2_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0012"
                        inner_column_with_ph_dict[column_2_name] = [
                            column_2_tag,
                            first_z_1_tag,
                            second_z_1_tag,
                        ]
                        # 0013 hinge
                        current_z_node_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_3_name = f"C_{story_num-1}_{x_num}_{y_num}_3"
                        column_3_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0013"
                        inner_column_with_ph_dict[column_3_name] = [
                            column_3_tag,
                            second_z_1_tag,
                            current_z_node_tag,
                        ]

    # ---------------- generate no ph model frame---------------------

    for story_num in range(1, len(z_grid) + 1):
        height = z_grid[story_num - 1]
        for x_num in range(len(x_grid)):
            x = x_grid[x_num]
            for y_num in range(len(y_grid)):
                y = y_grid[y_num]

                # write node
                node_name = f"N_{story_num}_{x_num}_{y_num}"
                node_dict[node_name] = [x, y, height]

                if story_num != 1:
                    # separate inner and outer
                    if (
                        x_num == len(x_grid) - 1
                        or x_num == 0
                        or y_num == len(y_grid) - 1
                        or y_num == 0
                    ):
                        # write column
                        former_story = z_grid[story_num - 1]
                        column_name = f"C_{story_num-1}_{x_num}_{y_num}"
                        cuurent_z_node_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        former_z_node_tag = (
                            f"{story_num-1}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0011"
                        outer_column_dict[column_name] = [
                            x,
                            y,
                            former_story,
                            x,
                            y,
                            height,
                            int(column_tag),
                            int(former_z_node_tag),
                            int(cuurent_z_node_tag),
                        ]
                    else:
                        # write column
                        former_story = z_grid[story_num - 1]
                        column_name = f"C_{story_num-1}_{x_num}_{y_num}"
                        cuurent_z_node_tag = (
                            f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        former_z_node_tag = (
                            f"{story_num-1}{int(x_num):01d}{int(y_num):01d}000"
                        )
                        column_tag = f"9{int(story_num-1):02d}{int(x_num):01d}{int(y_num):01d}0011"
                        inner_column_dict[column_name] = [
                            x,
                            y,
                            former_story,
                            x,
                            y,
                            height,
                            int(column_tag),
                            int(former_z_node_tag),
                            int(cuurent_z_node_tag),
                        ]

                # write x beam
                if x_num != 0 and story_num != 1:
                    former_x = x_grid[x_num - 1]
                    x_beam_name = f"B_{story_num}_{x_num-1}_{y_num}_{x_num}_{y_num}"
                    current_x_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                    )
                    former_x_node_tag = (
                        f"{story_num}{int(x_num-1):01d}{int(y_num):01d}000"
                    )
                    x_beam_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}1001"
                    )
                    x_beam_dict[x_beam_name] = [
                        former_x,
                        y,
                        height,
                        x,
                        y,
                        height,
                        int(x_beam_tag),
                        int(former_x_node_tag),
                        int(current_x_node_tag),
                    ]

                # write y beam
                if y_num != 0 and story_num != 1:
                    former_y = y_grid[y_num - 1]
                    y_beam_name = f"B_{story_num}_{x_num}_{y_num-1}_{x_num}_{y_num}"
                    current_y_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num):01d}000"
                    )
                    former_y_node_tag = (
                        f"{story_num}{int(x_num):01d}{int(y_num)-1:01d}000"
                    )
                    y_beam_tag = (
                        f"8{int(story_num):02d}{int(x_num):01d}{int(y_num):01d}0101"
                    )
                    y_beam_dict[y_beam_name] = [
                        x,
                        former_y,
                        height,
                        x,
                        y,
                        height,
                        int(y_beam_tag),
                        int(former_y_node_tag),
                        int(current_y_node_tag),
                    ]

        # write master node for every floor
        if story_num != 0 and story_num != 1:
            master_node_name = f"M_{story_num}"
            max_x_num = len(x_grid)
            max_y_num = len(y_grid)
            floor = story_num
            node_tag = int(f"{floor}{max_x_num:01d}{max_y_num:01d}")
            x = x_max / 2
            y = y_max / 2
            master_node_dict[master_node_name] = [x, y, height, node_tag]

    # write into txt file for all details
    Structure_folder = tar_dir + "/Structure"
    if os.path.exists(Structure_folder) == False:
        os.mkdir(Structure_folder)
    node_file_path = Structure_folder + "/node.txt"
    with open(node_file_path, "w") as f:
        f.write(json.dumps(node_dict))

    floor_node_dict_file_path = Structure_folder + "/floor_node.txt"
    with open(floor_node_dict_file_path, "w") as f:
        f.write(json.dumps(floor_node_dict))

    plastic_hinge_node_dict_file_path = Structure_folder + "/ph_node.txt"
    with open(plastic_hinge_node_dict_file_path, "w") as f:
        f.write(json.dumps(plastic_hinge_node_dict))

    master_node_dict_file_path = Structure_folder + "/m_node.txt"
    with open(master_node_dict_file_path, "w") as f:
        f.write(json.dumps(master_node_dict))

    x_beam_dict_file_path = Structure_folder + "/x_beam.txt"
    with open(x_beam_dict_file_path, "w") as f:
        f.write(json.dumps(x_beam_dict))

    y_beam_dict_file_path = Structure_folder + "/y_beam.txt"
    with open(y_beam_dict_file_path, "w") as f:
        f.write(json.dumps(y_beam_dict))

    inn_column_dict_file_path = Structure_folder + "/inner_column.txt"
    with open(inn_column_dict_file_path, "w") as f:
        f.write(json.dumps(inner_column_dict))

    out_column_dict_file_path = Structure_folder + "/outer_column.txt"
    with open(out_column_dict_file_path, "w") as f:
        f.write(json.dumps(outer_column_dict))

    x_beam_with_ph_dict_file_path = Structure_folder + "/x_beam_w_ph.txt"
    with open(x_beam_with_ph_dict_file_path, "w") as f:
        f.write(json.dumps(x_beam_with_ph_dict))

    y_beam_with_ph_dict_file_path = Structure_folder + "/y_beam_w_ph.txt"
    with open(y_beam_with_ph_dict_file_path, "w") as f:
        f.write(json.dumps(y_beam_with_ph_dict))

    inn_column_with_ph_dict_file_path = Structure_folder + "/inner_column_w_ph.txt"
    with open(inn_column_with_ph_dict_file_path, "w") as f:
        f.write(json.dumps(inner_column_with_ph_dict))

    out_column_with_ph_dict_file_path = Structure_folder + "/outer_column_w_ph.txt"
    with open(out_column_with_ph_dict_file_path, "w") as f:
        f.write(json.dumps(outer_column_with_ph_dict))

    return (
        node_dict,
        plastic_hinge_node_dict,
        master_node_dict,
        x_beam_dict,
        y_beam_dict,
        inner_column_dict,
        outer_column_dict,
        x_beam_with_ph_dict,
        y_beam_with_ph_dict,
        inner_column_with_ph_dict,
        outer_column_with_ph_dict,
    )


def assign_ground_motion(tar_dir_each, ground_motion_dir):
    gm_names = os.listdir(ground_motion_dir)
    gm_name = random.choice(gm_names)

    if os.path.exists(tar_dir_each) == False:
        os.mkdir(tar_dir_each)
    ground_motion = ground_motion_dir + "//" + gm_name
    new_ground_motion_dir = tar_dir_each + "//GroundMotion"
    if os.path.exists(new_ground_motion_dir) == False:
        os.mkdir(new_ground_motion_dir)
    else:
        for files in os.listdir(new_ground_motion_dir):
            files_path = new_ground_motion_dir + "//" + files
            os.remove(files_path)

    for file in os.listdir(ground_motion):
        filename = file.replace(".txt", "").split("_")
        if filename[1] == "FN":
            ground_motion_x = ground_motion + "//" + file
            shutil.copy(ground_motion_x, new_ground_motion_dir)
        elif filename[1] == "FP":
            ground_motion_y = ground_motion + "//" + file
            shutil.copy(ground_motion_y, new_ground_motion_dir)
