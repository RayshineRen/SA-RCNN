import os
import time
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
torch.set_default_dtype(torch.float32)

torch.manual_seed(66)
np.random.seed(66)

dx_2d_op = [
    [
        [
            [0, 0, 1 / 12, 0, 0],
            [0, 0, -8 / 12, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 8 / 12, 0, 0],
            [0, 0, -1 / 12, 0, 0],
        ]
    ]
]

dy_2d_op = [
    [
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1 / 12, -8 / 12, 0, 8 / 12, -1 / 12],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    ]
]

# Discrete Laplacian operator (2D)
lapl_op = [
    [
        [
            [0, 0, -1 / 12, 0, 0],
            [0, 0, 4 / 3, 0, 0],
            [-1 / 12, 4 / 3, -5, 4 / 3, -1 / 12],
            [0, 0, 4 / 3, 0, 0],
            [0, 0, -1 / 12, 0, 0],
        ]
    ]
]

derivative_t = [[[-1, 1, 0]]]


class Pi_block(nn.Module):
    def __init__(
        self, hidden_size=4, input_kernel_size=1, input_stride=1, input_padding=0
    ):
        super(Pi_block, self).__init__()
        self.input_kernel_size = input_kernel_size
        self.input_stride = input_stride
        self.input_padding = input_padding
        self.hidden_size = hidden_size
        self.dt = 0.001
        self.dx = 1.0 / 128
        self.dy = 1.0 / 128
        self.nu_up = 0.0108  # nu from 0 to upper bound (two times the estimate)
        # Design the laplace_u term
        np.random.seed(1234)
        self.CA = torch.nn.Parameter(
            torch.tensor(np.random.rand(), dtype=torch.float32), requires_grad=True
        )
        self.CB = torch.nn.Parameter(
            torch.tensor(np.random.rand(), dtype=torch.float32), requires_grad=True
        )
        # Conv2d operator as Laplace operator
        self.W_laplace = nn.Conv2d(
            in_channels=1,
            out_channels=1,
            kernel_size=5,
            stride=self.input_stride,
            padding=0,
            bias=False,
        )
        self.W_laplace.weight.data = torch.tensor(lapl_op, dtype=torch.float32) / (
            self.dx * self.dy
        )
        self.W_laplace.weight.requires_grad = False

        # Parallel Conv2d Layers (three layers)
        # Nonlinear term for u (up to 3rd order)
        self.Wh1_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh2_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh3_u = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        # Aggregate conv layer 1x1
        self.Wh4_u = nn.Conv2d(
            in_channels=self.hidden_size,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # Nonlinear term for v (up to 3rd order)
        self.Wh1_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh2_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh3_v = nn.Conv2d(
            in_channels=2,
            out_channels=self.hidden_size,
            kernel_size=self.input_kernel_size,
            stride=self.input_stride,
            padding=0,
            bias=True,
        )
        self.Wh4_v = nn.Conv2d(
            in_channels=self.hidden_size,
            out_channels=1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # initialize filter's weight and bias
        self.filter_list = [
            self.Wh1_u,
            self.Wh2_u,
            self.Wh3_u,
            self.Wh4_u,
            self.Wh1_v,
            self.Wh2_v,
            self.Wh3_v,
            self.Wh4_v,
        ]

        self.init_filter(self.filter_list, 0.5)

    def init_filter(self, filter_list, c):
        for filter in filter_list:
            filter.weight.data.uniform_(
                -c * np.sqrt(1 / np.prod(filter.weight.shape[:-1])),
                c * np.sqrt(1 / np.prod(filter.weight.shape[:-1])),
            )
            if filter.bias is not None:
                filter.bias.data.fill_(0.0)

    def forward(self, h_prev):
        h_pad = torch.cat((h_prev[:, :, :, -2:], h_prev, h_prev[:, :, :, 0:2]), dim=3)
        h_pad = torch.cat((h_pad[:, :, -2:, :], h_pad, h_pad[:, :, 0:2, :]), dim=2)
        u_prev = h_prev[:, 0:1, :, :]
        v_prev = h_prev[:, 1:2, :, :]
        u_res = self.nu_up * torch.sigmoid(self.CA) * self.W_laplace(
            h_pad[:, 0:1, :, :]
        ) + self.Wh4_u(self.Wh1_u(h_pad) * self.Wh2_u(h_pad) * self.Wh3_u(h_pad))
        v_res = self.nu_up * torch.sigmoid(self.CB) * self.W_laplace(
            h_pad[:, 1:2, :, :]
        ) + self.Wh4_v(self.Wh1_v(h_pad) * self.Wh2_v(h_pad) * self.Wh3_v(h_pad))
        u_next = u_prev + self.dt * u_res
        v_next = v_prev + self.dt * v_res
        h_next = torch.cat((u_next, v_next), dim=1)
        return h_next


class PeRCNN(nn.Module):
    def __init__(
        self,
        init_state,
        hidden_size,
        input_kernel_size,
        input_stride,
        input_padding,
        steps=1,
    ):
        super(PeRCNN, self).__init__()
        self.init_state = init_state
        self.steps = steps
        self.pi_block = Pi_block(
            hidden_size, input_kernel_size, input_stride, input_padding
        )

    def forward(self):
        internal_state = self.init_state
        output_states = [self.init_state]
        for _ in range(self.steps):
            internal_state = self.pi_block(internal_state)
            output_states.append(internal_state)
        return output_states


class Conv1dDeriv(nn.Module):
    def __init__(self, DerFilter, resol, kernel_size):
        super(Conv1dDeriv, self).__init__()
        self.resol = resol
        self.kernel_size = kernel_size
        self.in_channels = 1
        self.out_channels = 1
        self.filter = nn.Conv1d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            1,
            padding=0,
            bias=False,
        )
        self.filter.weight = nn.Parameter(
            torch.FloatTensor(DerFilter), requires_grad=False
        )

    def forward(self, input):
        derivative = self.filter(input)
        return derivative / self.resol


class Conv2dDeriv(nn.Module):
    def __init__(self, DerFilter, resol, kernel_size):
        super(Conv2dDeriv, self).__init__()
        self.resol = resol
        self.kernel_size = kernel_size
        self.in_channels = 1
        self.out_channels = 1
        self.filter = nn.Conv2d(
            self.in_channels,
            self.out_channels,
            self.kernel_size,
            1,
            padding=0,
            bias=False,
        )
        self.filter.weight = nn.Parameter(
            torch.FloatTensor(DerFilter), requires_grad=False
        )

    def forward(self, input):
        derivative = self.filter(input)
        return derivative / self.resol


class loss_gen(nn.Module):
    def __init__(self, dt=0.0125, dx=0.2, dy=0.2):
        super(loss_gen, self).__init__()
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.deriv_lap = Conv2dDeriv(lapl_op, self.dx * self.dy, 5).cuda()
        self.deriv_t = Conv1dDeriv(derivative_t, self.dt, 3).cuda()
        self.deriv_x = Conv2dDeriv(dx_2d_op, self.dx, 5).cuda()
        self.deriv_y = Conv2dDeriv(dy_2d_op, self.dy, 5).cuda()

    def forward(self, o):
        # Padding x axis due to periodic boundary condition
        o = torch.cat((o[:, :, :, -2:], o, o[:, :, :, 0:3]), dim=3)
        # Padding y axis due to periodic boundary condition
        o = torch.cat((o[:, :, -2:, :], o, o[:, :, 0:3, :]), dim=2)
        # time derivative
        out = o[:, :, 2:-2, 2:-2]
        u = out[0:-2, 0:1, :, :]
        v = out[0:-2, 1:2, :, :]
        lenx, leny, lent = out.shape[3], out.shape[2], out.shape[0]
        o_conv1d = out.permute(2, 3, 1, 0)
        o_conv1d = o_conv1d.reshape(leny * lenx, 2, lent)
        u_t = self.deriv_t(o_conv1d[:, 0:1, :])
        v_t = self.deriv_t(o_conv1d[:, 1:2, :])
        u_t = u_t.reshape(leny, lenx, 1, lent - 2)
        v_t = v_t.reshape(leny, lenx, 1, lent - 2)
        u_t = u_t.permute(3, 2, 0, 1)
        v_t = v_t.permute(3, 2, 0, 1)
        # spatial derivative
        lap_u = self.deriv_lap(o[0:-2, 0:1, :, :])
        lap_v = self.deriv_lap(o[0:-2, 1:2, :, :])
        u_x = self.deriv_x(o[0:-2, 0:1, :, :])
        u_y = self.deriv_y(o[0:-2, 0:1, :, :])
        v_x = self.deriv_x(o[0:-2, 1:2, :, :])
        v_y = self.deriv_y(o[0:-2, 1:2, :, :])
        # residual
        f_u = u_t - 0.005 * lap_u + u * u_x + v * u_y
        f_v = v_t - 0.005 * lap_v + u * v_x + v * v_y
        return f_u, f_v


def save_model(model, model_name, save_path):
    """save the model"""
    torch.save(model.state_dict(), save_path + model_name + ".pt")


def load_model(model, model_name, save_path):
    """load the model"""
    model.load_state_dict(torch.load(save_path + model_name + ".pt"))


def inference(model):
    model.init_state = torch.tensor(init_state, dtype=torch.float32).cuda()
    output = model()
    output = torch.cat(tuple(output), dim=0)
    # Padding x axis due to periodic boundary condition
    output = torch.cat((output, output[:, :, :, 0:1]), dim=3)
    output = torch.cat((output, output[:, :, 0:1, :]), dim=2)
    # calculate the relative L2 error
    u_pred = output[:, 0:1, :, :]
    u_true = truth[:, 0:1, :, :].cuda()
    v_pred = output[:, 1:2, :, :]
    v_true = truth[:, 1:2, :, :].cuda()
    u_error = torch.norm(u_pred - u_true, 2) / torch.norm(u_true, 2)
    v_error = torch.norm(v_pred - v_true, 2) / torch.norm(v_true, 2)
    return u_error, v_error


def choose_best_model(model, best_model):
    """choose the best model"""
    # Model do the inference
    u_error_m, v_error_m = inference(model)
    # best_model do the inference
    if best_model is None:
        best_model = PeRCNN(
            init_state,
            hidden_size,
            input_kernel_size,
            input_stride,
            input_padding,
            steps,
        ).cuda()
    u_error_b, v_error_b = inference(best_model)
    # choose the best model
    if u_error_m < u_error_b and v_error_m < v_error_b:
        save_model(model, "rcnn_o_best", save_path)
        load_model(best_model, "rcnn_o_best", save_path)
    elif u_error_m + v_error_m < u_error_b + v_error_b:
        save_model(model, "rcnn_o_best", save_path)
        load_model(best_model, "rcnn_o_best", save_path)
    else:
        pass
    return best_model


def train(model, ic, n_iters, loss_gene, learning_rate, save_path):
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.96)
    mse_loss = nn.MSELoss()
    losses = []
    epoch = 0
    best_perform_iter = n_iters // 6 * 5
    best_model = None
    for epoch in range(n_iters):
        optimizer.zero_grad()
        model.init_state = torch.tensor(ic, dtype=torch.float32).cuda()
        output = model()
        output = torch.cat(tuple(output), dim=0)
        f_u, f_v = loss_gene(output)
        loss = mse_loss(f_u, torch.zeros_like(f_u)) + mse_loss(
            f_v, torch.zeros_like(f_v)
        )
        loss.backward(retain_graph=True)
        losses.append(loss.item())
        optimizer.step()
        scheduler.step()
        # print loss
        if epoch % 250 == 0:
            print(
                "[%d/%d %d%%] Epoch loss: %.15f, "
                % (epoch, n_iters, (epoch / n_iters * 100.0), loss.item())
            )
            for param_group in optimizer.param_groups:
                print("LR: ", param_group["lr"])
        # save model
        if epoch % 100 == 0:
            print("save model!")
            save_model(model, "rcnn_pde_o", save_path)
        if epoch >= best_perform_iter:
            best_model = choose_best_model(model, best_model)
            # save best model
            save_model(best_model, "rcnn_o_best", save_path)
    # save losses
    np.save(save_path + "losses.npy", np.array(losses))
    u_error, v_error = inference(best_model)
    return u_error, v_error


# define hyperparameters
input_kernel_size = 5
input_stride = 1
input_padding = 0
hidden_sizes = [4, 8, 16, 32]
# hidden_size = 32
dt = 0.001
dx = 1.0 / 128
dy = 1.0 / 128
steps = 401
learning_rate = 2e-3
n_iters = 15000
# load data
path = "/home/ray/code/test/PDE/PeRCNN/ForwardSimulationOfPDEs/2d_burgers/"
data_path = "/home/ray/code/test/PDE/PeRCNN/ForwardSimulationOfPDEs/2d_burgers/data/"
UV = sio.loadmat(data_path + "Burgers_1501x2x128x128_[dt=001].mat")["uv"]
init = 0
U0 = UV[init + 0 : init + 1, 0:1, :, :]
V0 = UV[init + 0 : init + 1, 1:2, :, :]
h0 = torch.cat((torch.tensor(U0), torch.tensor(V0)), dim=1)
init_state = h0.cuda()
# for inference
truth = UV
truth = torch.tensor(truth, dtype=torch.float32)
truth = torch.cat((truth, truth[:, :, :, 0:1]), dim=3)
truth = torch.cat((truth, truth[:, :, 0:1, :]), dim=2)
truth = truth[init : init + steps + 1, :, :, :]
# training
for hidden_size in hidden_sizes:
    save_path = path + "model/n_iter%d/h%d/" % (n_iters, hidden_size)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model = PeRCNN(
        init_state, hidden_size, input_kernel_size, input_stride, input_padding, steps
    )
    model = model.cuda()
    loss_generator = loss_gen(dt, dx, dy)
    start_time = time.time()
    u_error, v_error = train(
        model, init_state, n_iters, loss_generator, learning_rate, save_path
    )
    end_time = time.time()
    print("The training time is: ", (end_time - start_time))
    # save results
    with open(save_path + "results.txt", "w") as f:
        f.write("hidden_size: %d\n" % hidden_size)
        f.write("input_kernel_size: %d\n" % input_kernel_size)
        f.write("input_stride: %d\n" % input_stride)
        f.write("input_padding: %d\n" % input_padding)
        f.write("steps: %d\n" % steps)
        f.write("init_learning_rate: %.5f\n" % learning_rate)
        f.write("n_iters: %d\n" % n_iters)
        f.write("u_error: %.15f\n" % u_error)
        f.write("v_error: %.15f\n" % v_error)
        f.write("training time: %.15f\n" % (end_time - start_time))
