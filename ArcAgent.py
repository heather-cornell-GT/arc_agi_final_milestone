import numpy as np
from ArcProblem import ArcProblem
from scipy import ndimage
from ArcData import ArcData
from ArcSet import ArcSet
from collections import Counter
class ArcAgent:
    def __init__(self):
        """
        You may add additional variables to this init method. Be aware that it gets called only once
        and then the make_predictions method will get called several times.
        """
        """
                making rule sets so that i can apply them easier later. 
                this is giving the agent a 'helping hand'
                """
        self.debug = False
        self.current_rule = None
        self.debug_only = None
        self.current_problem = None
        self.output_shape = None
        self.rules = [
            "rotate_90","rotate_180","rotate_270","flip_up_down",
            "flip_left_right","transpose","crop_nonzero","left_right_and",
            "left_right_or","left_right_nor","top_bottom_and","top_bottom_or",
            "top_bottom_nor","no_change",  ### above are the rules from Milestone A/B
            ##Module 1 = geometry, Module 2 = color maps, Module 3 = cropping

            ##milestone C additions
            "tile", "scale", "mirror_tile", #Module 4: tiling & scaling;  # 62c24649
            "sep_and", "sep_or", "sep_xor", "sep_nor",  #Module 6: partition on a divider line, then SEARCH the combination rule (and/or/xor/...) against training
            "sep_nand", "sep_first_only", "sep_last_only",
            "sep_overlay",
            "shapes_with_holes_4", "shapes_with_holes_8",  #Module 5: connected components, adjacency searched
            "fill_enclosed", #Module 5 (+ Module 8's "reserved placeholder" idea)

            #milestone D additions
            "mirror_tile_even",
            "sep_fit",
            "marker_line",
            "crop_recolor_by_key",
            "connect_aligned",
            "left_right_xor", "top_bottom_xor",
            "outline_closed",

            #final milestone additions
            "symmetry_up_and_down",
            "hollow_out_shape",
            "dilate_pixel",
            "connect_same_row", "connect_same_column", "connect_same_row_column",
            "staircasing_color",
            "magnetic_pixels_to_edge",
            "drag_inner_pixel_outside",
            "grab_inner_color",
            "draw_square_spiral",
            "draw_v_with_stripes",
            "get_speck_color_and_fill_space",
            "complete_image_by_mirroring",
            "count_colors_and_draw_bar_chart",
            "find_arrow_and_draw_line",
            "paint_diagonal_rays", "paint_straight_rays", "paint_all_rays",
            "cut_out_inner_box_from_corners",
            "shoot_lines_by_color",
            "add_bar_chart_from_block_count",
            "rings_and_specks"
        ]
        for k in range(1, 8):
            self.rules.append(f"draw_square_spiral@{k}")
        for color in range(1, 10):
            self.rules.append(f"move_pixel_to_{color}")
        for color in range(1, 10):
            self.rules.append(f"add_path_starting_at_{color}")
        self.all_colors = set()
        self.touching_pixels = np.ones((3, 3), dtype=bool)
        self.line_directions = {}
        self.factor = None   #(rows, cols) scale factor, grabbing from the training pairs so we can rescale later



    def make_predictions(self, arc_problem: ArcProblem) -> list[np.ndarray]:
        """
        Write the code in this method to solve the incoming ArcProblem.
        Your agent will receive 1 problem at a time.

        You can add up to THREE (3) the predictions to the
        predictions list provided below that you need to
        return at the end of this method.

        In the Autograder, the test data output in the arc problem will be set to None
        so your agent cannot peek at the answer (even on the public problems).

        Also, if you return more than 3 predictions in the list it
        is considered an ERROR and the test will be automatically
        marked as INCORRECT.

        A maximum of three distinct predictions is returned.

        agent tries 3 general rules:
        1. rotate the grid 180 degrees.
        2. crop empty space around the non-black object.
        3. learn a color replacement rule.

        then, a rule is only used if it works for every training example.
        """

        predictions, training  = [], []

        #grab the training examples the same way we did in Milestone A
        for pair in arc_problem.training_set():
            train_input = pair.get_input_data().data()
            train_output = pair.get_output_data().data()
            training.append((train_input, train_output))

        test_input = arc_problem.test_set().get_input_data().data()
        self.current_problem = arc_problem.problem_name()
        self.current_rule = "setup"
        self.log(f"##### {self.current_problem}: {len(training)} training pairs, test input shape {test_input.shape}#####")
        for i, (train_input, train_output) in enumerate(training):
            self.log(f"pair {i + 1}: {train_input.shape} -> {train_output.shape}")

        self.factor = self.find_factor_value(training)
        self.output_shape = self.find_output_shape(training)
        self.all_colors = self.find_all_colors(training, test_input)
        self.line_directions = self.learn_line_directions(training)
        self.current_rule = "setup"
        self.log("inferred factor:", self.factor)

        #testing out each of the rules defined earlier one by one
        for rule_name in self.rules:
            if self.rule_works(training, rule_name): #check if the rules by themself give the correct answer
                answer = self.apply_rule(rule_name, test_input)
                self.log("PASSES every training pair by itself")
                self.add_answer(predictions, answer)
            else:
                color_map = self.learn_color_map(training, rule_name)
                if color_map is not None:
                    answer = self.apply_rule(rule_name, test_input)
                    if answer is not None:
                        answer = self.change_out_colors(answer, color_map)
                        self.add_answer(predictions, answer)
                else:
                    #the literal color map failed, so try matching colors by their ROLE instead
                    role_map = self.learn_color_role_mapping(training, rule_name)
                    if role_map is not None:
                        answer = self.apply_rule(rule_name, test_input)
                        if answer is not None:
                            answer = self.try_matching_color_role(answer, role_map, test_input)
                            if answer is not None:
                                self.log("passes with role map", role_map)
                                self.add_answer(predictions, answer)
        self.current_rule = "result"
        if not predictions:
            self.log("NO rule worked -> returning an empty list")
        else:
            self.log(f"returning {min(len(predictions), 3)} prediction(s) out of {len(predictions)} candidate(s)")
            for i, answer in enumerate(predictions[:3]):
                self.log(f"prediction {i + 1}:\n{answer}")
        return predictions[:3]

    def apply_rule(self, rule_name, grid):
        """
        apply each rule to the grid and if it works, return it
        """
        self.current_rule = rule_name
        if "@" in rule_name:
            base_rule, t = rule_name.split("@")
            rotated = self.apply_rule(base_rule, self.turn(grid, int(t)))
            if rotated is None:
                return None
            return self.turn_back(rotated, int(t))
        if rule_name == "no_change":
            return grid.copy()
        if rule_name == "rotate_90":
            return np.rot90(grid, 1)
        if rule_name == "rotate_180":
            return np.rot90(grid, 2)
        if rule_name == "rotate_270":
            return np.rot90(grid, 3)
        if rule_name == "flip_up_down":
            return np.flipud(grid)
        if rule_name == "flip_left_right":
            return np.fliplr(grid)
        if rule_name == "transpose":
            return grid.T
        if rule_name == "crop_nonzero":
            return self.crop_nonzero(grid)
        if rule_name.startswith("left_right_"):
            modification = rule_name.replace("left_right_", "")
            return self.compare_halves(grid, "left_right", modification)
        if rule_name.startswith("top_bottom_"):
            modification = rule_name.replace("top_bottom_", "")
            return self.compare_halves(grid, "top_bottom", modification)

        if rule_name in ("tile", "scale", "mirror_tile","mirror_tile_even"):
            return self.resize_grid_by_factor(grid, rule_name)
        if rule_name.startswith("sep_"):
            #print('placeholder for 3428a4f5')
            return self.combine_grids(grid, rule_name.replace("sep_", ""))
        if rule_name == "fill_enclosed":
            return self.fill_enclosed(grid)
        if rule_name.startswith("shapes_with_holes_"):
            return self.find_shapes_with_holes(grid, int(rule_name[-1]))
        if rule_name == "marker_line":
            return self.marker_line_for_cells_with_the_same_color(grid)
        if rule_name == "crop_recolor_by_key":
            return self.crop_biggest_object_and_recolor(grid)
        if rule_name == "connect_aligned":
            return self.connect_aligned_objects(grid)
        if rule_name == "outline_closed":
            return self.outline_closed_shapes_in_grid(grid)
        if rule_name == "symmetry_up_and_down":
            return self.add_symmetries_to_grid(grid, np.flipud)
        if rule_name == "hollow_out_shape":
            return self.hollow_out_shape(grid)
        if rule_name == "dilate_pixel":
            return self.dilate_pixel(grid)
        if rule_name.startswith("connect_same_"):
            return self.connect_same_color_pixels_in_row_or_column(grid, rule_name.replace("connect_same_", ""))
        if rule_name == "staircasing_color":
            return self.staircasing_color(grid)
        if rule_name == "magnetic_pixels_to_edge":
            return self.magnetic_pixels_to_edge(grid)
        if rule_name == "drag_inner_pixel_outside":
            return self.drag_inner_pixel_outside(grid)
        if rule_name == "grab_inner_color":
            return self.grab_inner_color(grid)
        if rule_name == "draw_square_spiral":
            return self.draw_square_spiral(grid)
        if rule_name == "draw_v_with_stripes":
            return self.draw_v_with_stripes(grid)
        if rule_name == "get_speck_color_and_fill_space":
            return self.get_speck_color_and_fill_space(grid)
        if rule_name == "complete_image_by_mirroring":
            return self.complete_image_by_mirroring(grid)
        if rule_name == "count_colors_and_draw_bar_chart":
            return self.count_colors_and_draw_bar_chart(grid)
        if rule_name == "find_arrow_and_draw_line":
            return self.find_arrow_and_draw_line(grid)
        if rule_name.startswith("move_pixel_to_"):
            mover = int(rule_name.replace("move_pixel_to_", ""))  #"step_toward_3" -> 3
            return self.move_pixel_to_(grid, mover)
        if rule_name.startswith("add_path_starting_at_"):
            start_color = int(rule_name.replace("add_path_starting_at_", ""))  # "draw_path_from_1" -> 1
            return self.add_path_starting_at_(grid, start_color)
        if rule_name.startswith("paint_"):
            which = rule_name.replace("paint_", "").replace("_rays","")  # "paint_diagonal_rays" -> "diagonal"  # "diagonal", "straight" or "all"
            return self.paint_from_pixels(grid, which)
        if rule_name == "cut_out_inner_box_from_corners":
            return self.cut_out_inner_box_from_corners(grid)
        if rule_name == "shoot_lines_by_color":
            return self.shoot_lines_by_color(grid)
        if rule_name == "add_bar_chart_from_block_count":
            return self.add_bar_chart_from_block_count(grid)
        if rule_name == "rings_and_specks":
            return self.rings_and_specks(grid)

        return None

    def rule_works(self, training, rule_name):
        ##check if the rule gives the right output, and if so, reutrn true
        for train_input, train_output in training:
            answer = self.apply_rule(rule_name, train_input)
            if answer is None:
                return False
            if not np.array_equal(answer, train_output):
                return False

        return True

    def add_answer(self, predictions, answer):
        #add the answer to the predictions list as long as it isnt empty
        if answer is None:
            return
        for existing in predictions:
            if np.array_equal(existing, answer):
                return

        predictions.append(answer)

    ##new helperes to try to solve hidden test cases in set B
    def turn(self, grid, t):
        #one of the 8 ways to turn/flip a grid: k = 0-3 rotates by 90 degrees k times, 4-7 flips first
        if t >= 4:
            grid = grid.T
        return np.rot90(grid, t % 4)

    def turn_back(self, grid, t):
        #undo turn(grid, k)
        grid = np.rot90(grid, -(t % 4))
        if t >= 4:
            grid = grid.T
        return grid

####TO DO
#write the functions to test the other rules like
####comparing halves of the training image s
    def crop_nonzero(self, grid):
        """Cut away the empty (0) border around everything else."""
        nonzero_cells = np.argwhere(grid != 0)

        if len(nonzero_cells) == 0:
            return None

        first_row, first_col = nonzero_cells.min(axis=0)
        last_row, last_col = nonzero_cells.max(axis=0)

        return grid[first_row:last_row + 1, first_col:last_col + 1].copy()
####crop nonzero
    def compare_halves(self, grid, direction, modification):
        """
        split the grid into two parts and see if they compare at all through ands ors nors
        """
        rows, cols = grid.shape
        if direction == "left_right":
            size = cols // 2
            if size == 0:
                return None
            first_half = grid[:, :size]
            second_half = grid[:, cols - size:]
        else:
            size = rows // 2
            if size == 0:
                return None
            first_half = grid[:size, :]
            second_half = grid[rows - size:, :]

        first_filled = first_half != 0
        second_filled = second_half != 0
        if modification == "and":  #filled in BOTH halves
            result = first_filled & second_filled
        elif modification == "or":  #filled in EITHER half
            result = first_filled | second_filled
        elif modification == "xor":
            result = first_filled ^ second_filled
        else:  #"nor": filled in NEITHER half
            result = ~(first_filled | second_filled)
        return result.astype(int)

####learning colors???
    #how to learn when colors are just swapped
    def learn_color_map(self, training, rule_name):
        """
        learns basic color swapping, like every yellow becomes a red, etc.
        """
        color_map = {}

        for train_input, train_output in training:
            #answer = self.apply_rule(rule_name, training)
            #print(f'train_input {train_input}, training: {training}')
            answer = self.apply_rule(rule_name, train_input)

            #print(f'ANSWER: {answer}, FLATTENED: {answer.flatten(), TRAIN FLATTTENED: {train_output.flatten()}')
            if answer is None or answer.shape != train_output.shape:
                return None
            for old_color, new_color in zip(answer.flatten(), train_output.flatten()):
                old_color = int(old_color)
                new_color = int(new_color)

                if old_color in color_map and color_map[old_color] != new_color:
                    return None  ##
                color_map[old_color] = new_color
        return color_map

    def change_out_colors(self, grid, color_map):
        """
        change the colors according to the color mpa that was learned earlier
        """
        result = grid.copy()
        for old_color, new_color in color_map.items():
            result[grid == old_color] = new_color

        return result

    ###################################
    #MILESTONE C FUNCTIONS
    ###################################
    def log(self, *things):
        if not self.debug:
            return
        if self.debug_only is not None and self.current_problem != self.debug_only:
            return
        print(f"  [{self.current_rule}]", *things)

    def background(self, grid):
        #step 1: if there is any black, treat it as the background
        if (grid == 0).any():
            return 0
        #step 2: no black in the grid, so get a count of the other colors in the grid
        color_counts = {}
        for row in grid:
            for pixel in row:
                color = int(pixel)
                if color in color_counts:
                    color_counts[color] += 1
                else:
                    color_counts[color] = 1

        # step 3: find color with the biggest color count
        most_color, color_count = None, 0
        for color, count in color_counts.items():
            if count > color_count:
                most_color, color_count = color, count
        return most_color

    ##module 4 - scaling and tiles
    def find_factor_value(self,training_set):
        """output size / input size, but only if every training pair is the same"""
        factors = set()
        #62c24649: train_input.shape = (3, 3), train_output.shape = (6, 6)
        for train_input, train_output in training_set:
            #62c24649: 6 % 3 = 0 and 6 % 3 = 0  so  both 0 (False), so keep going
            #3de23699: input (7, 7), output (3, 3) -> 3 % 7 = 3 (True), return None
            if train_output.shape[0] % train_input.shape[0] or train_output.shape[1] % train_input.shape[1]:
                self.log(f"infer_factor: {train_input.shape} to  {train_output.shape}  is not whole so its not a factor")
                return None

            #62c24649: (6 // 3, 6 // 3) = (2, 2)  ,, factors = {(2, 2)}
            factors.add((train_output.shape[0] // train_input.shape[0], train_output.shape[1] // train_input.shape[1]))

        if len(factors) != 1:
            self.log("infer_factor: pairs disagree:", factors)
            return None

        factor = factors.pop()
        #(1,1) means the output is same size as input
        return None if factor == (1, 1) else factor


    def resize_grid_by_factor(self, grid, rule):
        ####
        #module 4: grab the 'factor' from the training pairs and resize the grid with the factor instead of assuming its 2x2
        #####
        if self.factor == None:
            return None
        rows, cols = self.factor
        self.log(f"resize_by_factor: {rule} {grid.shape} by {self.factor}")
        #print(f'rows: {rows}, cols: {cols}')
        if rule == "tile":
            return np.tile(grid, (rows, cols))
        if rule == "scale":
            return np.kron(grid, np.ones((rows, cols), dtype=grid.dtype))
        grid_rows = []
        for x in range(rows):
            pixel_row = []
            for y in range(cols):
                block = grid
                flip = 0 if rule == "mirror_tile_even" else 1  #which tiles get flipped: even or odd to b ablew to solve c48954c1
                if x % 2 == flip:
                    block = np.flipud(block)
                if y % 2 == flip:
                    block = np.fliplr(block)
                pixel_row.append(block)
            grid_rows.append(np.hstack(pixel_row))
        return np.vstack(grid_rows)


    ##module 6 - grid partitioning
    def split_grids(self, grid):
    ##dividing the grid into multiple independent grids
        #print('test')
        background = self.background(grid)
        color_in_each_row, color_in_each_col = {},{}
        num_rows, num_cols = grid.shape[0], grid.shape[1]

        ##
        for row in range(num_rows):
            first = int(grid[row, 0])
            whole_row_same = (grid[row] == first).all()  #every cell in row r equals its first cell????
            if first != background and whole_row_same:
                if first not in color_in_each_row:
                    color_in_each_row[first] = []  #first time we see this color: start a list
                color_in_each_row[first].append(row)

        for col in range(grid.shape[1]):
            first = int(grid[0, col])
            whole_col_same = (grid[:, col] == first).all()
            if first != background and whole_col_same:
                if first not in color_in_each_col:
                    color_in_each_col[first] = []
                color_in_each_col[first].append(col)

        self.log(f"split_panels: grid {grid.shape}, background {background}, divider rows {color_in_each_row}, divider cols {color_in_each_col}")

        row_options = list(color_in_each_row.values()) + [[]]
        col_options = list(color_in_each_col.values()) + [[]]

        for rows in row_options:
            for cols in col_options:
                if not rows and not cols:
                    continue

                #aplit the grid between the dividers
                panels = []
                for top, bottom in self.spans(grid.shape[0], rows):
                    for left, right in self.spans(grid.shape[1], cols):
                        panels.append(grid[top:bottom, left:right])

                # ---- step 3: only accept the split if every panel is the same size ----
                #   cf98881b, cols [3]:    widths 3 and 10 -> different sizes, try next option
                #   cf98881b, cols [4, 9]: three 4x4 panels -> accept
                shapes = set()
                for p in panels:
                    shapes.add(p.shape)
                if len(panels) >= 2 and len(shapes) == 1 and panels[0].size > 0:
                    self.log(f"split_panels: rows {rows} cols {cols} -> {len(panels)} panels of {panels[0].shape}  ACCEPTED")
                    return panels
                self.log(f"split_panels: rows {rows} cols {cols} -> panel sizes {shapes}  rejected")
            self.log("split_panels: no split works")
            return None

    def spans(self, size, dividers):
        ##the leftovers from removing diviers in the grid like cf98881b columns or 3428a4f5 rows) set the edge of the grid as a divider so it knows where to stop (if two dividers hit eachother))
        result = []
        start = 0
        for d in dividers + [size]:
            if d > start:
                result.append((start, d))
            start = d + 1
        return result


    def combine_grids(self, grid, modification):
        ###module 6 trap --
        #print('test')
        background = self.background(grid)
        panels = self.split_grids(grid)
        if panels is None:
            return

        filled = [p != background for p in panels]
        self.log(f"combine_panels: '{modification}' on {len(panels)} panels, filled cells per panel {[int(f.sum()) for f in filled]}")

        if modification == "and":
            return np.logical_and.reduce(filled).astype(int)
        if modification == "or":
            return np.logical_or.reduce(filled).astype(int)
        if modification == "xor":
            return (np.sum(filled, axis=0) % 2 == 1).astype(int)
        if modification == "nor":
            return (~np.logical_or.reduce(filled)).astype(int)
        if modification == "nand":
            return (~np.logical_and.reduce(filled)).astype(int)
        if modification == "first_only":
            return (filled[0] & ~np.logical_or.reduce(filled[1:])).astype(int)
        if modification == "last_only":
            return (filled[-1] & ~np.logical_or.reduce(filled[:-1])).astype(int)
        if modification == "fit":
            first, second = panels[0], panels[1]
            holes = first == background
            pieces = second != background
            if np.array_equal(holes, pieces):
                return np.where(pieces, second, first)
            return first.copy()
        if modification == "overlay":
            result = panels[0].copy()
            for p in panels[1:]:
                empty = (result == background) & (p != background)
                result[empty] = p[empty]
            return result
        return None

    #Module 5: connected components

    def fill_enclosed(self, grid):
        """
        for pixels surrounded by color pixels
        """
        background = self.background(grid)
        borders = grid != background
        bordersplusinside = ndimage.binary_fill_holes(borders) & ~borders
        self.log(f"fill_enclosed: bg {background}, {int(borders.sum())} wall cells, {int(bordersplusinside.sum())} enclosed cells marked 10")
        result = grid.copy()
        result[bordersplusinside] = 10
        return result

    def find_shapes_with_holes(self, grid, connectivity):
        ### for objects with the same color that are wrapped around a hole
        ### for the scipy package, it uses 1 and 2. 1 = up down left and right touching, and 2 = those four plus the 4 diagonals.

        background = self.background(grid)
        result = grid.copy()
        if connectivity == 4:
            neighbours = 1
        else:
            neighbours = 2
        binary_structure = ndimage.generate_binary_structure(2, neighbours)

        colors = np.unique(grid)                       # [1, 9]
        #print(f'colors: {colors}')
        for color in colors:
            if color == background:
                continue

            CURRENT_color = (grid == color)

            #labels gives every shape its own number and puts it in labels, and count is the count of how many unique shapes there are
            labels, count = ndimage.label(CURRENT_color, structure=binary_structure)

            shapes_with_holes, result = 0, grid.copy()
            for shape_number in range(1, count + 1):
                shape = (labels == shape_number)
                #fill any hole in the shape, then compare cell counts. so if the count is different,m the shape had a hole
                filled = ndimage.binary_fill_holes(shape)
                cells_before_fill = shape.sum()
                cells_after_fill = filled.sum()
                if cells_after_fill > cells_before_fill:
                    result[shape] = 10  #learn_color_map turns 10 ti 8
                    shapes_with_holes += 1

            self.log(f"mark_holey_shapes ({connectivity}-conn): color {int(color)} has {count} shape(s), {shapes_with_holes} with a hole")
        return result

    ###################################
    # MILESTONE D FUNCTIONS
    ###################################
    def marker_line_for_cells_with_the_same_color(self, grid):
        # print(f'np.unique(grid) = {np.unique(grid)}')
        for color in np.unique(grid):
            color_in_cell = np.argwhere(grid == color)
            if len(color_in_cell) != 2:
                continue
            (row1, column1), (row2, column2) = color_in_cell
            # print(f'row1: {row1}, column1: {column1}, row2: {row2}, column2: {column2}')
            # print(f'color: {color}')
            # print(f'color_in_cell: {color_in_cell}')
            difference_in_row, difference_in_column = row2 - row1, column2 - column1
            if difference_in_row != 0 and difference_in_column != 0 and abs(difference_in_row) != abs(
                    difference_in_column):
                continue

            #(+1, -1, or 0)
            row_step = self.direction_of_pixel(row1, row2)
            col_step = self.direction_of_pixel(column1, column2)

            result = grid.copy()
            current_row, current_col = row1 + row_step, column1 + col_step  # first cell after the marker
            while (current_row, current_col) != (row2, column2):
                result[current_row, current_col] = result[current_row, current_col] + 10
                current_row = current_row + row_step
                current_col = current_col + col_step
            return result
        return None

    def direction_of_pixel(self, start, end):
        if end > start:
            return 1
        if end < start:
            return -1
        return 0

    def crop_biggest_object_and_recolor(self,grid):
        ##crop the biggest object and changes its color using a key
        background = self.background(grid)

        surrounding_pixels = ndimage.generate_binary_structure(2, 2)
        labels, count = ndimage.label(grid != background, structure=surrounding_pixels)
        if count < 2:
            return None
        #print(f'label: {labels}, count: {count}')
        object_sizes = []
        for n in range(1, count + 1):
            object_cells = (labels == n)
            size = object_cells.sum()
            object_sizes.append(size)
        biggest_object = object_sizes.index(max(object_sizes)) + 1
        top, bottom, left, right = self.bounding_box(labels == biggest_object)

        picture = grid[top:bottom + 1, left:right + 1]
        colors_in_picture = set(np.unique(picture))
        color_mapping = {}

        for first, second in self.key_pairs(labels, count, biggest_object, grid):
            if first in colors_in_picture and second not in colors_in_picture:
                color_mapping[first] = second
            elif second in colors_in_picture and first not in colors_in_picture:
                color_mapping[second] = first
            else:
                color_mapping[second] = first
        result = picture.copy()
        for old_color, new_color in color_mapping.items():
            result[picture == old_color] = new_color
        return result

    def connect_aligned_objects(self, grid):
        background = self.background(grid)

        surrounding_pixels = ndimage.generate_binary_structure(2, 2)
        labels, count = ndimage.label(grid != background, structure=surrounding_pixels)
        pixel_boxes = []
        for n in range(1, count + 1):
            pixel_boxes.append(self.bounding_box(labels == n))

        result = grid.copy()

        for top_pixel_1, bottom_pixel_1, left_pixel_1, right_pixel_1 in pixel_boxes:
            for top_pixel_2, bottom_pixel_2, left_pixel_2, right_pixel_2 in pixel_boxes:
                center_row_1, center_row_2 = (top_pixel_1 + bottom_pixel_1) / 2, (top_pixel_2 + bottom_pixel_2) / 2
                center_col_1, center_col_2 = (left_pixel_1 + right_pixel_1) / 2, (left_pixel_2 + right_pixel_2) / 2

                #same center row, object 2 to the right to fill the gap between them
                if center_row_1 == center_row_2 and center_row_1 == int(center_row_1) and right_pixel_1 < left_pixel_2:
                    row = int(center_row_1)
                    gap = grid[row, right_pixel_1 + 1:left_pixel_2]
                    if (gap == background).all():
                        result[row, right_pixel_1 + 1:left_pixel_2] += 10

                if center_col_1 == center_col_2 and center_col_1 == int(center_col_1) and bottom_pixel_1 < top_pixel_2:
                    col = int(center_col_1)
                    gap = grid[bottom_pixel_1 + 1:top_pixel_2, col]
                    if (gap == background).all():
                        result[bottom_pixel_1 + 1:top_pixel_2, col] += 10
        return result

    def outline_closed_shapes_in_grid(self, grid):
        background = self.background(grid)
        ##same code from the previus 2 functoins
        surrounding_pixels = ndimage.generate_binary_structure(2, 2)
        labels, count = ndimage.label(grid != background, structure=surrounding_pixels)

        result = grid.copy()
        for n in range(1, count + 1):
            shape = (labels == n)

            #code from find_shape_with_holes function earlier
            filled = ndimage.binary_fill_holes(shape)
            inside = filled & ~shape
            if not inside.any():
                continue

            touching_outside_shape = ndimage.binary_dilation(shape, structure=surrounding_pixels)

            touching_cells_outer_ring = touching_outside_shape & ~filled & (grid == background)
            touching_cells_inner_ring = touching_outside_shape & inside & (grid == background)
            result[touching_cells_outer_ring] = 10
            result[touching_cells_inner_ring] = 20
        return result

    ###################################
    # MILESTONE FINAL FUNCTIONS
    ###################################
    def add_symmetries_to_grid(self, grid, flipping):
        ###f25ffba3
        background = self.background(grid)

        mirrored_input_grid = flipping(grid)
        result = grid.copy()
        empty_pixels_on_new_half = (result == background) & (mirrored_input_grid != background)
        result[empty_pixels_on_new_half] = mirrored_input_grid[empty_pixels_on_new_half]
        self.log(f"complete_symmetry: background {background}, filled {int(empty_pixels_on_new_half.sum())} empty cell(s) from the mirror")
        return result

    def hollow_out_shape(self, grid):
        #4347f46a
        background = self.background(grid)
        result = grid.copy()
        grid_rows, grid_cols = grid.shape

        for r in range(1, grid_rows - 1):
            for c in range(1, grid_cols - 1):
                color = grid[r, c]
                if color == background:
                    continue
                ##print(f'color: {color}, r: {r}, c: {c}')
                neighbourhood = grid[r - 1:r + 2, c - 1:c + 2]  # the 3x3 box centered on (r, c)
                if (neighbourhood == color).all():
                    result[r, c] = background
        return result

    def dilate_pixel(self, grid): ## ce22a75a
        background = self.background(grid)
        result = np.full_like(grid, background)
        grid_rows, grid_cols = grid.shape ##same code from previous functiuon
        pixels_in_grid = np.argwhere(grid != background)

        for row, col in pixels_in_grid:
            top, bottom = max(0, row - 1), min(grid_rows, row + 2)  # clip the 3x3 block at the grid edges
            left, right = max(0, col - 1), min(grid_cols, col + 2)
            result[top:bottom, left:right] = grid[row, col]
        self.log(f"dilate: background {background}, grew {len(pixels_in_grid)} pixel(s) into 3x3 blocks")
        return result

    def connect_same_color_pixels_in_row_or_column(self, grid, mode):
        ##22eb0ac0
        background = self.background(grid)
        result = grid.copy() ##same code from previous functiuon
        rows, cols = grid.shape
        lines_in_new_grid = []
        if "r" in mode:
            for r in range(rows):
                colored = np.nonzero(grid[r, :] != background)[0]   # columns of the colored cells in row r
                for i in range(len(colored) - 1):
                    start, end = colored[i], colored[i + 1]
                    if grid[r, start] == grid[r, end] and end - start > 1:
                        result[r, start + 1:end] = grid[r, start]##fill the gap in the result

        if "c" in mode:
            for c in range(cols):
                colored = np.nonzero(grid[:, c] != background)[0]  ##rows of the colored cells in column c
                for i in range(len(colored) - 1):
                    start, end = colored[i], colored[i + 1]
                    if grid[start, c] == grid[end, c] and end - start > 1:
                        result[start + 1:end, c] = grid[start, c]

        self.log(f"connect_same_color ({mode}): background {background}, filled {int((result != grid).sum())} cell(s)")
        return result

    def staircasing_color(self, grid):
        ##bbc9ae5d
        background = self.background(grid)
        rows, cols = grid.shape #same code from previous function
        length, height = 0, cols // 2

        if rows != 1:
            return None  #only works on a single-row input
        color = grid[0, 0]
        if color == background:
            return None

        while length < cols and grid[0, length] == color:
            length += 1
        result = np.full((height, cols), background, dtype=grid.dtype)
        for r in range(height):
            run = min(cols, length + r)  # one longer each row, but never past the edge
            result[r, :run] = color
        self.log(f"staircase: color {color}, starting run {length}, output {height}x{cols}")
        return result

    def magnetic_pixels_to_edge(self, grid):
        # background = self.background(grid)
        rows, cols = grid.shape
        if rows < 3 or cols < 3:
            return None
        background = self.background(grid)
        edges = {
            "top": grid[0, 1:-1],
            "bottom": grid[-1, 1:-1],
            "left": grid[1:-1, 0],
            "right": grid[1:-1, -1],
        }
        edge_for_color = {}
        for grid_side, edge in edges.items():
            color = int(edge[0])
            if color != background and (edge == color).all():  # a solid line of one color
                edge_for_color[color] = grid_side
        if len(edge_for_color) < 2:
            return None
        solid_sides = edge_for_color.values()

        # the inside area only leaves out the edges that are really there
        first_row = 1 if "top" in solid_sides else 0
        last_row = rows - 2 if "bottom" in solid_sides else rows - 1
        first_col = 1 if "left" in solid_sides else 0
        last_col = cols - 2 if "right" in solid_sides else cols - 1

        result = grid.copy()
        result[first_row:last_row + 1, first_col:last_col + 1] = background
        moved, removed = 0, 0
        for r in range(first_row, last_row + 1):
            for c in range(first_col, last_col + 1):
                color = int(grid[r, c])
                if color == background:
                    continue
                edge = edge_for_color.get(color)
                if edge == "top":
                    result[1, c] = color  # same column, row just under the top edge
                elif edge == "bottom":
                    result[rows - 2, c] = color  # same column, row just above the bottom edge
                elif edge == "left":
                    result[r, 1] = color  # same row, column just right of the left edge
                elif edge == "right":
                    result[r, cols - 2] = color  # same row, column just left of the right edge
                else:
                    removed += 1  # no edge has this color, so it disappears
                    continue
                moved += 1
        self.log(f"attract_to_border: edges {edge_for_color}, moved {moved}, removed {removed}")
        return result

    def drag_inner_pixel_outside(self, grid):
        ##f8a8fe49
        background = self.background(grid)

        colors = self.grab_colors_except_background_color(grid, background)
        if len(colors) != 2:
            return None

        first, second = colors
        if self.box_area(grid, first) >= self.box_area(grid, second):
            frame, inner = first, second
        else:
            frame, inner = second, first

        top, bottom, left, right = self.bounding_box(grid == frame)

        is_grid_top_solid_color = self.is_solid(grid[top, left:right + 1], frame)
        is_bottom_top_solid_color= self.is_solid(grid[bottom, left:right + 1], frame)
        is_left_top_solid_color= self.is_solid(grid[top:bottom + 1, left], frame)
        is_right_top_solid_color= self.is_solid(grid[top:bottom + 1, right], frame)
        horizontal_solid_colors = is_grid_top_solid_color and is_bottom_top_solid_color
        vertical_solid_colors = is_left_top_solid_color and is_right_top_solid_color

        if horizontal_solid_colors == vertical_solid_colors:
            return None

        result = grid.copy() ##move every inner pixel to its near3est wall
        result[grid == inner] = background

        for r, c in np.argwhere(grid == inner):
            if horizontal_solid_colors:
                new_r, new_c = self.reflect(r, top, bottom), c
            else:
                new_r, new_c = r, self.reflect(c, left, right)
            if new_r < 0 or new_r >= grid.shape[0] or new_c < 0 or new_c >= grid.shape[1]:
                return None
            result[new_r, new_c] = inner

        if horizontal_solid_colors:
            walls = "top/bottom"
        else:
            walls = "left/right"
        self.log(f"reflect_out_of_frame: frame {frame}, inner {inner}, walls {walls}")
        return result

    def box_area(self, grid, color):
        #how big a box you'd need to draw around every pixel of this color
        #helper function for drag_inner_pixel_outside
        rows, cols = np.nonzero(grid == color)  # row numbers and column numbers of those pixels

        top, bottom, left, right = self.bounding_box(grid == color)

        height = bottom - top + 1
        width = right - left + 1
        return height * width

    def is_solid(self, line, color):
        ##returns true or false if the entire row or column is that color
        #another helper function for drag_inner_pixel_outside
        for cell in line:
            if cell != color:
                return False
        return True

    def reflect(self, position, low_wall, high_wall):
        ##mirror a row or column number across whichever wall is closer
        #another helper function for drag_inner_pixel_outside
        if position - low_wall <= high_wall - position:
            wall = low_wall
        else:
            wall = high_wall
        return 2 * wall - position

    def grab_inner_color(self, grid):
        ##c8b7cc0f
        if self.output_shape is None:
            return None
        background = self.background(grid)
        colors_in_grid = self.grab_colors_except_background_color(grid, background)
        if len(colors_in_grid) != 2:
            return None

        first_color, second_color = colors_in_grid
        if np.sum(grid == first_color) >= np.sum(grid == second_color):
            outline, marker = first_color, second_color
        else:
            outline, marker = second_color, first_color

        rows, cols= np.nonzero(grid == outline)
        top, bottom, left, right = self.bounding_box(grid == outline)

        inside = grid[top:bottom + 1, left:right + 1]
        count = int(np.sum(inside == marker))##cvount the amount of markers in that oute4r box

        #build the cells as one long list, then fold it into rows
        out_rows, out_cols = self.output_shape
        total = out_rows * out_cols
        if count > total:
            return None  #
        cells = [marker] * count + [background] * (total - count)
        result = np.array(cells, dtype=grid.dtype).reshape(out_rows, out_cols)
        self.log(f"grab_inner_color: outline {outline}, marker {marker}, {count} inside -> {self.output_shape} output")
        return result

    def find_output_shape(self, training):
        ##check to see if each training output size it the same and return true if so
        first_shape = training[0][1].shape
        for train_input, train_output in training:
            if train_output.shape != first_shape:
                return None
        return first_shape

    def draw_square_spiral(self, grid):
        #28e73c20: draw a square spiral starting in the top-left corner with a 1-cell gap between the rings

        rows, cols = grid.shape
        painted = np.zeros((rows, cols), dtype=bool)

        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        direction = 0  # start by going right
        row, col = 0, 0  # start in the top-left corner
        painted[row, col] = True

        turns_in_a_row = 0
        while turns_in_a_row < 2:  #<2 means that it turned twice and it hit a will/its stuck in a box
            row_change, column_change = directions[direction]
            next_row = row + row_change
            next_col = col + column_change
            after_row = next_row + row_change
            after_col = next_col + column_change

            next_spiral_step_possible = (self.inside_grid(next_row, next_col, rows, cols) and not painted[next_row, next_col])
            if next_spiral_step_possible and self.inside_grid(after_row, after_col, rows, cols) and painted[after_row, after_col]:
                next_spiral_step_possible = False

            if next_spiral_step_possible:
                row, col = next_row, next_col
                painted[row, col] = True
                turns_in_a_row = 0
            else:
                direction = (direction + 1) % 4  # turn right (clockwise)
                turns_in_a_row += 1

        result = grid.copy()
        result[painted] = 10
        self.log(f"spiral: {rows}x{cols} grid, drew {int(painted.sum())} cells")
        return result

    def inside_grid(self, r, c, rows, cols):
        ##helper function for draw_square_spiral
        return 0 <= r < rows and 0 <= c < cols

    def draw_v_with_stripes(self,grid):
        ##c1990cce

        rows, cols = grid.shape
        if rows != 1: ##need to make sure there is only one row
            return None
        background = self.background(grid)
        pixels_with_color = np.nonzero(grid[0] != background)[0]
        if len(pixels_with_color) != 1:
            return None
        end_of_the_v_band = int(pixels_with_color[0])  # column of the V's point
        v_color = grid[0, end_of_the_v_band]
        output_grid_size = cols

        result = np.full((output_grid_size, output_grid_size), background, dtype=grid.dtype)

        ##draw the two sides of the V
        for row in range(output_grid_size):
            left_col = end_of_the_v_band - row
            right_col = end_of_the_v_band + row
            if left_col >= 0:
                result[row, left_col] = v_color
            if right_col < output_grid_size:
                result[row, right_col] = v_color

        ##draw the stripes in the V
        for shift in range(end_of_the_v_band - 4, -output_grid_size, -4):
            for row in range(output_grid_size):
                col = row + shift
                if col < 0 or col >= output_grid_size:
                    continue
                if row + col <= end_of_the_v_band + 1:
                    continue  #
                result[row, col] = 10
        self.log(f"v_with_stripes: tip at column {end_of_the_v_band}, color {v_color}, output {output_grid_size}x{output_grid_size}")
        return result

    def get_speck_color_and_fill_space(self, grid):
        #4b6b68e5

        background = self.background(grid)
        result = np.full_like(grid, background)  # start from an empty grid
        shape_with_single_color = self.grab_single_color_shapes(grid, background, min_size=6)

        for shape, color in shape_with_single_color:
            result[shape] = color
        if not shape_with_single_color:
            return None

        fill_shapes_with_speck_color = 0
        for shape, color in shape_with_single_color:
            inside_shape = self.enclosed_cells(shape)
            specks = grid[inside_shape]
            specks = specks[(specks != background) & (specks != color)]  #
            if len(specks) == 0:
                continue
            winner, _ = Counter(specks.tolist()).most_common(1)[0]  # most popular color
            result[inside_shape] = winner
            fill_shapes_with_speck_color += 1

        self.log(f"fill_closed_with_majority: {len(shape_with_single_color)} outline(s), filled {fill_shapes_with_speck_color} closed one(s)")
        return result

    def complete_image_by_mirroring(self, grid):
         #18419cfa

        background = self.background(grid)
        result = grid.copy()
        ##touching_pixels = np.ones((3, 3), dtype=bool)
        frames_found = 0
        for shape, color in self.grab_single_color_shapes(grid, background, min_size=8):
            if not self.enclosed_cells(shape).any():
                 continue
            frames_found += 1

            top, bottom, left, right = self.bounding_box(shape)
            box = result[top:bottom + 1, left:right + 1]  # a view: writing to box writes to result
            original = box.copy()

            ##copy the picture from its 3 mirror images into any empty cell
            for mirrored in (np.flipud(original), np.fliplr(original), np.rot90(original, 2)):
                empty = (box == background)
                picture = (mirrored != background) & (mirrored != color)
                box[empty & picture] = mirrored[empty & picture]

        if frames_found == 0:
            return None
        self.log(f"mirror_inside_frames: mirrored the picture in {frames_found} frame(s)")
        return result

    def count_colors_and_draw_bar_chart(self, grid):
        #9af7a82c
        counter = Counter(grid.flatten().tolist()).most_common()
        bar_height = counter[0][1]  # the biggest count
        bar_width = len(counter)  # one column per color
        result = np.zeros((bar_height, bar_width), dtype=grid.dtype)
        for column, (color, how_many) in enumerate(counter):
            result[:how_many, column] = color  # fill this column from the top down
        self.log(f"color_count_bar_chart: counts {counter} -> {bar_height}x{bar_width} chart")
        return result

    def find_arrow_and_draw_line(self, grid):
        #25d487eb
        background = self.background(grid)
        result = grid.copy()
        touching_pixels = np.ones((3, 3), dtype=bool)
        lines_to_draw = 0

        labels, count = ndimage.label(grid != background, structure=touching_pixels) #same from complete_image_by_mirroring function

        for number in range(1, count + 1):
            shape = (labels == number)
            pixels = np.argwhere(shape)

            color_counts = Counter(grid[shape].tolist())
            if len(color_counts) != 2: #find the pixel whos color only shows up once and grab it
                continue

            odd_shape_color = None
            for color, how_many in color_counts.items():
                if how_many == 1:
                    odd_shape_color = color
            if odd_shape_color is None:
                continue
            for row, col in pixels:
                if grid[row, col] == odd_shape_color:
                    odd_shape_row, odd_shape_col = row, col

            above = below = left = right = 0
            for row, col in pixels:
                if row < odd_shape_row:
                    above += 1
                if row > odd_shape_row:
                    below += 1
                if col < odd_shape_col:
                    left += 1
                if col > odd_shape_col:
                    right += 1
            moves = {"up": above, "down": below, "left": left, "right": right}
            direction_to_edge = max(moves, key=moves.get)  # the side with the most cells

            shift_direction = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
            row_change, col_change = shift_direction[direction_to_edge]

            #odd pixel in that direction to the edge color only background cells
            row, col = odd_shape_row + row_change, odd_shape_col + col_change
            while 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
                if grid[row, col] == background:
                    result[row, col] = odd_shape_color
                row, col = row + row_change, col + col_change
            lines_to_draw += 1

        if lines_to_draw == 0:
            return None
        self.log(f"shoot_line_from_arrow: drew {lines_to_draw} line(s)")
        return result

    def move_pixel_to_(self, grid, mover):
        #dc433765
        background = self.background(grid)

        cell_to_move = np.argwhere(grid == mover)
        if len(cell_to_move) != 1:
            return None
        row_to_move, col_to_move = cell_to_move[0]

        cells_not_to_move = np.argwhere((grid != background) & (grid != mover))
        if len(cells_not_to_move) != 1:
            return None
        target_row, target_col = cells_not_to_move[0]

        #grab the directions to move the cells that need to shift
        row_step = self.one_step(row_to_move, target_row)
        col_step = self.one_step(col_to_move, target_col)

        new_row, new_col = row_to_move + row_step, col_to_move + col_step
        if grid[new_row, new_col] != background:
            return None
        result = grid.copy()
        result[row_to_move, col_to_move] = background
        result[new_row, new_col] = mover
        self.log(f"step_toward: color {mover} moved from ({row_to_move}, {col_to_move}) to ({new_row}, {new_col})")
        return result

    def one_step(self, current, target, stop_distance=0):
        ##determine which way to move in one direction *(for rows or columns)
        ##+1 (down / right), -1 (up / left), or 0 (don't move)
        distance = target - current
        if distance > stop_distance:
            return 1
        if distance < -stop_distance:
            return -1
        return 0

    def add_path_starting_at_(self, grid, start_color):
        #992798f6
        background = self.background(grid)

        starting_pixel = np.argwhere(grid == start_color)
        if len(starting_pixel) != 1:
            return None
        target_pixel = np.argwhere((grid != background) & (grid != start_color))
        if len(target_pixel) != 1:
            return None
        row, col = starting_pixel[0]
        target_row, target_col = target_pixel[0]

        result = grid.copy()
        steps_taken = 0
        while abs(target_row - row) > 1 or abs(target_col - col) > 1:
            rows_left_to_target = target_row - row  # how far the target still is, up/down
            cols_left_to_target = target_col - col

            row_step = self.one_step(row, target_row, stop_distance=1)
            col_step = self.one_step(col, target_col, stop_distance=1)

            row, col = row + row_step, col + col_step
            result[row, col] = 10  # mark the path
            steps_taken += 1

        self.log(f"draw_path_from: color {start_color}, path of {steps_taken} cell(s)")
        return result

    def paint_from_pixels(self, grid, direction):
        background = self.background(grid)

        diagonal = [(-1, -1), (-1, 1), (1, -1), (1, 1)]  # up-left, up-right, down-left, down-right
        straight = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        if direction == "diagonal":
            directions = diagonal
        elif direction == "straight":
            directions = straight
        else:
            directions = diagonal + straight
        result = grid.copy()
        pixels = np.argwhere(grid != background)
        if len(pixels) == 0:
            return None


        for start_row, start_col in pixels:
            color = grid[start_row, start_col]
            for row_change, col_change in directions:
                self.draw_ray(grid, result, start_row, start_col, row_change, col_change, color)
        self.log(f"paint_from_pixels: {len(pixels)} pixel(s), {direction} directions")
        return result

    def draw_ray(self, grid, result, start_row, start_col, row_change, col_change, color):
        #draw a line of 'color' from just past (start_row, start_col) to the edge, only on empty cells
        background = self.background(grid)
        rows, cols = grid.shape
        for distance in range(1, max(rows, cols)):  # 1 step away, 2 steps away, ...
            row = start_row + distance * row_change
            col = start_col + distance * col_change
            if row < 0 or row >= rows or col < 0 or col >= cols:
                break  # fell off the grid: this ray is done
            if grid[row, col] == background:
                result[row, col] = color


    #################
    #b94a9452 and f76d97a5
    ################
    def learn_color_role_mapping(self, training, rule_name):
        #same idea as learn_color_map, but it learns roles instead of colors, like "the most common color becomes the second most common color"
        role_map = {}
        for train_input, train_output in training:
            answer = self.apply_rule(rule_name, train_input)
            if answer is None or answer.shape != train_output.shape:
                return None
            roles = self.color_roles(train_input)
            rows, cols = answer.shape
            for row in range(rows):
                for col in range(cols):
                    old_role = self.role_of(answer[row, col], roles)  # role of the rule's color here
                    new_role = self.role_of(train_output[row, col], roles)  # role of the expected color here
                    if not self.add_to_map(role_map, old_role, new_role):
                        return None
        return role_map

    def role_of(self, color, roles):
        #color role look up
        color = int(color)
        if color in roles:
            return roles[color]
        return ("same", color)

    def add_to_map(self, mapping, old, new):
        if old in mapping and mapping[old] != new:
            return False
        mapping[old] = new
        return True

    def color_roles(self, grid):
        """give every color in an input grid a 'role' instead of a fixed number"""
        roles = {}
        for color in self.all_colors:
            roles[color] = ("same", color)

        all_other_colors = []
        for color in np.unique(grid):
            color = int(color)
            if color not in self.all_colors:
                count = np.sum(grid == color)
                total = int(count)
                pair = (total, color)
                all_other_colors.append(pair)
        all_other_colors.sort(reverse=True)  #most common role first

        for rank, (how_many, color) in enumerate(all_other_colors):
            roles[color] = ("rank", rank)
        return roles

    def find_all_colors(self, training, test_input):
        #grab the colors that show up in EVERY input grid --training inputs and the test input
        colors = set(np.unique(test_input).tolist())
        for train_input, train_output in training:
            colors = colors & set(np.unique(train_input).tolist())
        return colors

    def try_matching_color_role(self, answer, role_map, test_input):
        #turn the learned roles back into real colors using the test input's own roles
        roles = self.color_roles(test_input)
        color_for_role = {}
        for color, role in roles.items():
            color_for_role[role] = color

        result = answer.copy()
        for color in np.unique(answer).tolist():
            role = self.role_of(color, roles)
            if role not in role_map:
                continue  #never saw this role in trainin
            unseen_role = role_map[role]
            if unseen_role[0] == "same":
                new_color = unseen_role[1]
            elif unseen_role in color_for_role:
                new_color = color_for_role[unseen_role]
            else:
                return None  #the test grid doesn't have a color for this role
            result[answer == color] = new_color
        return result

    def cut_out_inner_box_from_corners(self, grid):
        #3de23699: has four pixels of one color in each corner, and removes the inner box not including the edges with the pixel colors
        for color in np.unique(grid):
            corner_pixels = (grid == color)
            if corner_pixels.sum() != 4: ## need exactly four corner color pixels to solve this problem
                continue

            top, bottom, left, right = self.bounding_box(corner_pixels)
            corners = [grid[top, left], grid[top, right], grid[bottom, left], grid[bottom, right]]
            if any(corner != color for corner in corners):
                continue

            inside = grid[top + 1:bottom, left + 1:right]  # +1 / no +1 skips the corner rows and columns
            if inside.size == 0:
                continue
            self.log(f"crop_inside_corners: corner color {color}, cropped {inside.shape[0]}x{inside.shape[1]}")
            return inside.copy()
        return None

    def bounding_box(self, mask):
        ##top, bottom, left, right of the smallest box around every True cell in mask
        rows, cols = np.nonzero(mask)
        return rows.min(), rows.max(), cols.min(), cols.max()

    def grab_colors_except_background_color(self, grid, background):
        #list of every color in the grid except the background
        colors = []
        for color in np.unique(grid):
            if color != background:
                colors.append(int(color))
        return colors

    def grab_single_color_shapes(self, grid, background, min_size=1):
        #grab every one color shape in the grid
        shapes = []
        for color in np.unique(grid):
            if color == background:
                continue
            labels, count = ndimage.label(grid == color, structure=self.touching_pixels)
            for number in range(1, count + 1):
                shape = (labels == number)
                if shape.sum() >= min_size:
                    shapes.append((shape, color))
        return shapes

    def enclosed_cells(self, shape):
        return ndimage.binary_fill_holes(shape) & ~shape

    def shoot_lines_by_color(self, grid):
        #5c0a986e: every shape shoots diagonal rays in the direction(s) learned for its color"""
        if not self.line_directions:
            return None

        background = self.background(grid)
        result = grid.copy()
        lines_drawn = 0
        for shape, color in self.grab_single_color_shapes(grid, background):
            for row_change, col_change in self.line_directions.get(int(color), []):
                for row, col in self.line_cells(grid, shape, row_change, col_change):
                    result[row, col] = color
                lines_drawn += 1
        if lines_drawn == 0:
            return None
        self.log(f"shoot_rays_by_color: learned {self.line_directions}, drew {lines_drawn} ray(s)")
        return result


    def line_cells(self, grid,  shape, row_change, col_change):

        background = self.background(grid)
        top, bottom, left, right = self.bounding_box(shape)

        #pick the corner the line leaves from
        if row_change < 0:
            row = top  #going up: leave from the top edge
        else:
            row = bottom  #going down: leave from the bottom edge
        if col_change < 0:
            col = left  #going left: leave from the left edge
        else:
            col = right  #going right: leave from the right edge

        rows, cols = grid.shape
        cells = []
        row, col = row + row_change, col + col_change
        while self.inside_grid(row, col, rows, cols):
            if grid[row, col] == background:
                cells.append((row, col))
            row, col = row + row_change, col + col_change
        return cells

    def learn_line_directions(self, training):

        diagonals = [(-1, -1), (-1, 1), (1, -1), (1, 1)]  #up-left, up-right, down-left, down-right
        working_lines = set()
        bad_lines = set()

        for train_input, train_output in training:
            if train_input.shape != train_output.shape:
                return {}
            background = self.background(train_input)
            for shape, color in self.grab_single_color_shapes(train_input, background):
                color = int(color)
                for row_change, col_change in diagonals:
                    cells = self.line_cells(train_input, shape, row_change, col_change)
                    if len(cells) == 0:
                        continue

                    line_is_there = True
                    for row, col in cells:
                        if train_output[row, col] != color:
                            line_is_there = False
                            break

                    pair = (color, (row_change, col_change))
                    if line_is_there:
                        working_lines.add(pair)
                    else:
                        bad_lines.add(pair)

                ##keep the pairs that worked and were never ruled out, grouped by color
            line_directions = {}
            for color, direction in working_lines - bad_lines:
                if color not in line_directions:
                    line_directions[color] = []
                line_directions[color].append(direction)
            return line_directions

    def add_bar_chart_from_block_count(self, grid):
        #81c0276b: look at the dividier klines and find the colored block in each section. count the number of those colored blocks amd draw a bar chart

        background = self.background(grid)
        dividers = self.find_divider_colors(grid, background)
        if not dividers:
            return None

        #count the separate blocks of each color
        counts = []
        for color in self.grab_colors_except_background_color(grid, background):
            if color in dividers:
                continue  #
            labels, how_many = ndimage.label(grid == color)
            counts.append((how_many, color))
        if not counts:
            return None

        counts.sort()

        #one row per color, as wide as the biggest count
        width = counts[-1][0]
        result = np.full((len(counts), width), background, dtype=grid.dtype)
        for row, (how_many, color) in enumerate(counts):
            result[row, :how_many] = color  # fill this row from the left
        self.log(f"count_blocks_and_draw_bar_chart: dividers {dividers}, counts {counts}")
        return result

    def find_divider_colors(self, grid,background):
        dividers = set()
        for color in np.unique(grid):
            if color == background:
                continue
            is_color = (grid == color)
            full_row = is_color.all(axis=1).any()  # is there a row that is ALL this color?
            full_col = is_color.all(axis=0).any()  # is there a column that is ALL this color?
            if full_row or full_col:
                dividers.add(int(color))
        return dividers

    def rings_and_specks(self, grid):
        #f35d900a: there ar4 four pixels in the corner of the grid with opposite colors. each pixel gets a 3x3 ring of the other color, and dotted lines connect
        background = self.background(grid)
        pixels = np.argwhere(grid != background)
        if len(pixels) != 4:
            return None

        top, bottom, left, right = self.bounding_box(grid != background)
        if top == bottom or left == right:
            return None  #if theyre all on one row or column its not a rectangle
        corners = [grid[top, left], grid[top, right], grid[bottom, left], grid[bottom, right]]
        if any(corner == background for corner in corners):
            return None
        rows, columns = [top, bottom], [left, right]

        colors = self.grab_colors_except_background_color(grid, background)
        if len(colors) != 2:
            return None
        other_color = {colors[0]: colors[1], colors[1]: colors[0]}
        result = grid.copy()

        for col in self.dashed_line_positions(left, right):
            result[top, col] = 10  #top edge
            result[bottom, col] = 10  #bottom edge
        for row in self.dashed_line_positions(top, bottom):
            result[row, left] = 10  #left edge
            result[row, right] = 10  #right edge

        neighbours = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1), (0, 1),
                      (1, -1), (1, 0), (1, 1)]
        for row, col in pixels:
            ring_color = other_color[int(grid[row, col])]
            for row_change, col_change in neighbours:
                r, c = row + row_change, col + col_change
                if self.inside_grid(r, c, grid.shape[0], grid.shape[1]):
                    result[r, c] = ring_color

        self.log(f"draw_rings_and_dotted_lines: rows {rows}, cols {columns}, colors {colors}")
        return result

    def dashed_line_positions(self, start, end):
        ## for f35d900a, we have to drawa dashed lines between the two rings.
        first, last = start + 2, end - 2
        gap_length = last - first + 1
        positions = []
        for offset in range(0, gap_length, 2):
            if offset > (gap_length - 1) / 2:
                break
            positions.append(first + offset)
            positions.append(last - offset)
        return positions
