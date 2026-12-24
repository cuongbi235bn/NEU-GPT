# Thêm thư viện này ở đầu ô code
from torch.cuda.amp import GradScaler, autocast

scaler = GradScaler()
print("\n🔥 LÒ LUYỆN ĐAN ĐANG CHẠY CHẾ ĐỘ TĂNG TỐC (MIXED PRECISION)...\n") # Đã thêm xuống dòng để đầu ra trông gọn hơn

# Đã di chuyển phần training loop xuống dưới cùng để phù hợp với việc định nghĩa các lớp và khởi tạo model
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import os # Đã thêm os để sử dụng os.path.exists

# 1. CẤU HÌNH THIẾT BỊ
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 ĐỘNG CƠ ĐANG CHẠY TRÊN: {device.type.upper()}")

# 2. DỮ LIỆU ĐÀI TẠO (DÁN TOÀN BỘ 32 NGÀNH VÀO ĐÂY)
qa_dataset = [
    # --- DÁN TOÀN BỘ DATA CỦA CƯỜNG VÀO ĐÂY ---
   "[Q] điểm chuẩn ngành thương mại điện tử là bao nhiêu [A] điểm chuẩn là hai bảy phẩy năm [EOS]",
    "[Q] thương mại điện tử lấy mấy điểm [A] điểm chuẩn là hai bảy phẩy năm [EOS]",
    "[q] cho xin mã ngành bds neu với ạ [a] mã ngành bất động sản trường neu là bảy ba bốn không một một sáu [eos]",
    "[q] mã ngành bất động sản kote quốc dân là bn v [a] mã ngành bất động sản trường neu là bảy ba bốn không một một sáu [eos]",
    "[q] e muốn đk ngành bđs neu thì ghi mã j [a] mã ngành bất động sản trường neu là bảy ba bốn không một một sáu [eos]",
    "[q] mng cho e xin mã ngành bất động sản trường neu nhe [a] mã ngành bất động sản trường neu là bảy ba bốn không một một sáu [eos]",
    "[q] ngành bất động sản của neu mã số mấy vại [a] mã ngành bất động sản trường neu là bảy ba bốn không một một sáu [eos]",

    "[q] chỉ tiêu bđs neu năm nay lấy bn mng [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án khoa chuyên ngành [eos]",
    "[q] hai không hai tư trường neu lấy bao nhiêu slot cho ngành bđs v [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án khoa chuyên ngành [eos]",
    "[q] năm hai không hai tư ngành bất động sản neu lấy đông hong [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án khoa chuyên ngành [eos]",
    "[q] cho e xin chỉ tiêu tuyển sinh ngành bđs neu năm hai không hai tư [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án khoa chuyên ngành [eos]",
    "[q] bđs neu hai không hai tư tuyển bao nhiu người [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án khoa chuyên ngành [eos]",

    "[q] neu xét bđs khối nào thế mng [a] tổ hợp xét tuyển ngành bất động sản gồm a không không, a không một, d không một, d không bảy [eos]",
    "[q] ngành bất động sản đh kinh tế quốc dân tuyển tổ hợp gì v [a] tổ hợp xét tuyển ngành bất động sản gồm a không không, a không một, d không một, d không bảy [eos]",
    "[q] thi khối d không một vào bđs neu đc khum [a] tổ hợp xét tuyển ngành bất động sản gồm a không không, a không một, d không một, d không bảy [eos]",
    "[q] bđs neu xét tuyển những khối nào z [a] tổ hợp xét tuyển ngành bất động sản gồm a không không, a không một, d không một, d không bảy [eos]",
    "[q] em khối a không không với d không bảy có vô dc ngành bds neu k [a] tổ hợp xét tuyển ngành bất động sản gồm a không không, a không một, d không một, d không bảy [eos]",

    "[q] bđs neu hai không hai tư lấy bnh điểm thế ạ [a] điểm chuẩn năm hai không hai tư dao động ổn định trên ngưỡng hai sáu điểm [eos]",
    "[q] cho xin điểm chuẩn bất động sản năm hai không hai tư [a] điểm chuẩn năm hai không hai tư dao động ổn định trên ngưỡng hai sáu điểm [eos]",
    "[q] hai k hai tư ngành bđs neu điểm cao khum [a] điểm chuẩn năm hai không hai tư dao động ổn định trên ngưỡng hai sáu điểm [eos]",
    "[q] mng ui điểm chuẩn năm nay ngành bđs là bao nhiu z [a] điểm chuẩn năm hai không hai tư dao động ổn định trên ngưỡng hai sáu điểm [eos]",
    "[q] điểm thi hai sáu đỗ bds neu năm hai ko hai tư khum [a] điểm chuẩn năm hai không hai tư dao động ổn định trên ngưỡng hai sáu điểm [eos]",

    "[q] năm ngoái bđs neu lấy bnh điểm [a] điểm chuẩn năm hai không hai ba là hai sáu phẩy bốn không điểm [eos]",
    "[q] điểm chuẩn hai không hai ba ngành bất động sản là mấy v [a] điểm chuẩn năm hai không hai ba là hai sáu phẩy bốn không điểm [eos]",
    "[q] mng cho e hỏi điểm năm hai không hai ba ngành bđs neu [a] điểm chuẩn năm hai không hai ba là hai sáu phẩy bốn không điểm [eos]",
    "[q] hai không hai ba điểm chuẩn bđs có cao khum ạ [a] điểm chuẩn năm hai không hai ba là hai sáu phẩy bốn không điểm [eos]",
    "[q] xin điểm chuẩn bất động sản neu năm hai k hai ba [a] điểm chuẩn năm hai không hai ba là hai sáu phẩy bốn không điểm [eos]",

    "[q] học phí bđs neu một năm là bao nhiu [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai hai triệu vnđ trên năm học [eos]",
    "[q] học bđs ở neu có đắt k mng review e vs [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai hai triệu vnđ trên năm học [eos]",
    "[q] cho xin info học phí ngành bất động sản [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai hai triệu vnđ trên năm học [eos]",
    "[q] một năm học bđs ở n e u hết tầm bnh tiền v [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai hai triệu vnđ trên năm học [eos]",
    "[q] tiền học phí ngành bds hệ chuẩn neu chát k ạ [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai hai triệu vnđ trên năm học [eos]",

    "[q] bds neu xét theo ptxt nào thế [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] phương thức tuyển sinh bđs neu ntn v mng [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] xét tuyển kết hợp chiếm bnh phần trăm vào ngành bds neu [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] bđs neu có xét chứng chỉ khum hay chỉ lấy điểm thi thpt thui [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] cho e xin các phương thức xét tuyển ngành bất động sản neu [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",

    "[q] học bđs neu ra trường làm gì mng [a] cơ hội việc làm gồm chuyên gia thẩm định giá bất động sản, quản trị viên danh mục đầu tư địa ốc, chuyên viên phân tích thị trường công nghệ bất động sản, giám đốc phát triển dự án quy hoạch đô thị [eos]",
    "[q] ngành bất động sản học xong có dễ xin việc khum [a] cơ hội việc làm gồm chuyên gia thẩm định giá bất động sản, quản trị viên danh mục đầu tư địa ốc, chuyên viên phân tích thị trường công nghệ bất động sản, giám đốc phát triển dự án quy hoạch đô thị [eos]",
    "[q] ra trường làm nghề gì nếu học bđs ở n e u v ạ [a] cơ hội việc làm gồm chuyên gia thẩm định giá bất động sản, quản trị viên danh mục đầu tư địa ốc, chuyên viên phân tích thị trường công nghệ bất động sản, giám đốc phát triển dự án quy hoạch đô thị [eos]",
    "[q] mng ơii học bất động sản ra có làm sếp dự án đc k [a] cơ hội việc làm gồm chuyên gia thẩm định giá bất động sản, quản trị viên danh mục đầu tư địa ốc, chuyên viên phân tích thị trường công nghệ bất động sản, giám đốc phát triển dự án quy hoạch đô thị [eos]",
    "[q] xin review cơ hội việc làm ngành bđs neu sau khi tốt nghiệp [a] cơ hội việc làm gồm chuyên gia thẩm định giá bất động sản, quản trị viên danh mục đầu tư địa ốc, chuyên viên phân tích thị trường công nghệ bất động sản, giám đốc phát triển dự án quy hoạch đô thị [eos]"
    "[q] cho e xin mã ngành hệ thống thông tin của neu ạ [a] mã ngành hệ thống thông tin là mã chuyên biệt thuộc khoa công nghệ thông tin [eos]",
    "[q] đk ngành hệ thống thông tin neu mã gì mng [a] mã ngành hệ thống thông tin là mã chuyên biệt thuộc khoa công nghệ thông tin [eos]",
    "[q] mã ngành httt neu là j v [a] mã ngành hệ thống thông tin là mã chuyên biệt thuộc khoa công nghệ thông tin [eos]",
    "[q] mã chuyên ngành httt kinh tế quốc dân [a] mã ngành hệ thống thông tin là mã chuyên biệt thuộc khoa công nghệ thông tin [eos]",
    "[q] mng ui mã ngành hệ thống thông tin đhktqd là bao nhiêu [a] mã ngành hệ thống thông tin là mã chuyên biệt thuộc khoa công nghệ thông tin [eos]",

    "[q] năm hai không hai tư httt neu lấy bn slot [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án năm ngành công nghệ mở mới [eos]",
    "[q] chỉ tiêu hệ thống thông tin neu hai không hai tư ntn ạ [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án năm ngành công nghệ mở mới [eos]",
    "[q] trường neu tuyển bnh người ngành httt năm nay z [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án năm ngành công nghệ mở mới [eos]",
    "[q] ngành httt hai k hai tư lấy đông k mng [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án năm ngành công nghệ mở mới [eos]",
    "[q] xin chỉ tiêu tuyển sinh hai không hai tư ngành httt n e u [a] chỉ tiêu tuyển sinh hai không hai tư phân bổ theo đề án năm ngành công nghệ mở mới [eos]",

    "[q] httt neu xét khối nào v [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] thi khối a không không zô đc hệ thống thông tin neu khum [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] neu ngành httt nhân đôi môn gì thế ạ [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] các tổ hợp xét tuyển hệ thống thông tin đh ktqd [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] môn toán có nhân hệ số hai khi xét httt neu k [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",

    "[q] điểm chuẩn httt neu hai không hai tư bnh v [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy chín mươi tư điểm theo thang điểm bốn mươi [eos]",
    "[q] hai k hai tư httt lấy mấy điểm [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy chín mươi tư điểm theo thang điểm bốn mươi [eos]",
    "[q] điểm chuẩn năm hai không hai tư ngành hệ thống thông tin là bao nhiu ạ [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy chín mươi tư điểm theo thang điểm bốn mươi [eos]",
    "[q] thi ba lăm rưỡi đỗ httt n e u k mng [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy chín mươi tư điểm theo thang điểm bốn mươi [eos]",
    "[q] cho e hỏi điểm chuẩn hai không hai tư ngành hệ thống thông tin [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy chín mươi tư điểm theo thang điểm bốn mươi [eos]",

    "[q] điểm chuẩn hai không hai ba ngành httt neu [a] điểm chuẩn năm hai không hai ba được cập nhật mới do thuộc định hướng mở rộng công nghệ [eos]",
    "[q] năm hai không hai ba httt lấy bnh điểm thế mng [a] điểm chuẩn năm hai không hai ba được cập nhật mới do thuộc định hướng mở rộng công nghệ [eos]",
    "[q] xin info điểm chuẩn httt năm hai k hai ba [a] điểm chuẩn năm hai không hai ba được cập nhật mới do thuộc định hướng mở rộng công nghệ [eos]",
    "[q] đhktqd ngành httt hai không hai ba điểm có cao k [a] điểm chuẩn năm hai không hai ba được cập nhật mới do thuộc định hướng mở rộng công nghệ [eos]",
    "[q] điểm năm ngoái ngành httt là nhiu v ạ [a] điểm chuẩn năm hai không hai ba được cập nhật mới do thuộc định hướng mở rộng công nghệ [eos]",

    "[q] học phí httt neu bnh một năm z [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] một năm học hệ thống thông tin n e u hết mấy tiền [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] cho xin học phí dự kiến ngành httt nhe mng [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] ngành hệ thống thông tin học phí có chát k ạ [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] rv học phí httt hệ chuẩn đhktqd [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",

    "[q] ptxt ngành httt neu ntn v ạ [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] xét tuyển kết hợp httt chiếm bn phần trăm [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] httt có xét điểm thpt k [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] cho e xin các phương thức xét tuyển zô hệ thống thông tin [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] chỉ lấy điểm thi thpt có đỗ httt neu k mng [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",

    "[q] học httt neu ra làm j [a] cơ hội việc làm gồm kỹ sư phát triển phần mềm kinh tế, chuyên viên thiết kế cấu trúc dữ liệu, lập trình viên hệ thống tài chính và chuyên gia bảo mật thông tin tài chính [eos]",
    "[q] hệ thống thông tin ra trường dễ xin việc khum [a] cơ hội việc làm gồm kỹ sư phát triển phần mềm kinh tế, chuyên viên thiết kế cấu trúc dữ liệu, lập trình viên hệ thống tài chính và chuyên gia bảo mật thông tin tài chính [eos]",
    "[q] học httt có làm lập trình viên đc k ạ [a] cơ hội việc làm gồm kỹ sư phát triển phần mềm kinh tế, chuyên viên thiết kế cấu trúc dữ liệu, lập trình viên hệ thống tài chính và chuyên gia bảo mật thông tin tài chính [eos]",
    "[q] rv cơ hội việc làm ngành hệ thống thông tin kinh tế quốc dân [a] cơ hội việc làm gồm kỹ sư phát triển phần mềm kinh tế, chuyên viên thiết kế cấu trúc dữ liệu, lập trình viên hệ thống tài chính và chuyên gia bảo mật thông tin tài chính [eos]",
    "[q] mng ui học httt ra làm kĩ sư phần mềm đúng k [a] cơ hội việc làm gồm kỹ sư phát triển phần mềm kinh tế, chuyên viên thiết kế cấu trúc dữ liệu, lập trình viên hệ thống tài chính và chuyên gia bảo mật thông tin tài chính [eos]"
    # ... training_data = [
    "[q] xin mã ngành htttql neu vs mng [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",
    "[q] mã ngành hệ thống thông tin quản lý trường ktqd là bn v [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",
    "[q] đk ngành hệ thống thông tin quản lý neu mã gì z [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",
    "[q] cho e xin mã số ngành htttql [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",
    "[q] điền mã ngành htttql neu ntn ạ [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",
    "[q] mã ngành hệ thống thông tin quản lí n e u nhe [a] mã ngành hệ thống thông tin quản lý neu là bảy ba bốn không bốn không năm [eos]",

    "[q] năm hai không hai tư htttql lấy bnh slot z [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",
    "[q] chỉ tiêu hệ thống thông tin quản lý neu năm nay [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",
    "[q] ktqd tuyển bnh người ngành htttql v mng [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",
    "[q] hai k hai tư ngành htttql lấy đông khum [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",
    "[q] cho xin info chỉ tiêu tuyển sinh htttql hai không hai tư [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",
    "[q] htttql neu năm nay có bao nhiu suất v ạ [a] chỉ tiêu tuyển sinh hai không hai tư là một trăm ba mươi lăm sinh viên [eos]",

    "[q] htttql neu xét tổ hợp nào thế ạ [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] e thi khối d không một zô hệ thống thông tin quản lý đc k [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] các khối xét tuyển htttql kinh tế quốc dân [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] môn toán có nhân hệ số hai khi xét htttql khum [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] khối a không không và a không một có xét htttql neu k mng [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",
    "[q] thi htttql bằng khối nào v ạ [a] tổ hợp xét tuyển gồm a không không, a không một, d không một, d không bảy với điểm môn toán hệ số hai [eos]",

    "[q] điểm chuẩn hai không hai tư ngành htttql là bnh [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",
    "[q] năm nay htttql lấy bao nhiêu điểm z mng [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",
    "[q] hai k hai tư htttql neu điểm có chót vót k [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",
    "[q] ba sáu điểm có đỗ hệ thống thông tin quản lý neu khum [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",
    "[q] cho e xin điểm chuẩn hệ thống thông tin quản lý năm hai k hai tư [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",
    "[q] htttql hai k tư thang điểm bốn mươi là nhiu điểm v [a] điểm chuẩn năm hai không hai tư là ba sáu phẩy ba sáu điểm theo thang điểm bốn mươi [eos]",

    "[q] điểm chuẩn hai không hai ba ngành htttql neu [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] năm ngoái hệ thống thông tin quản lý lấy mấy điểm [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] hai k hai ba htttql điểm cao k ạ [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] cho t xin điểm htttql năm hai không hai ba nha [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] mng ơi điểm chuẩn năm hai không hai ba ngành này là bn v [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] điểm trúng tuyển htttql năm ngoái theo thang bốn mươi [a] điểm chuẩn năm hai không hai ba là ba sáu phẩy một lăm điểm theo thang điểm bốn mươi [eos]",

    "[q] học phí htttql neu chát k mng [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên năm học [eos]",
    "[q] rv học phí ngành hệ thống thông tin quản lý neu e vs [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] một năm học htttql ở ktqd hết mấy tiền ạ [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] xin info học phí hệ chuẩn ngành htttql [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] học htttql tốn bn tiền một năm z [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] đóng học phí ngành hệ thống thông tin quản lý có đau ví khum [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",

    "[q] htttql neu xét theo ptxt nào thế [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] phương thức xét tuyển htttql có những j ạ [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] xét kết hợp chiếm bn phần trăm z mng [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] điểm thpt có xét vô htttql đc k [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] các pt xét tuyển hệ thống thông tin quản lý n e u [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] tuyển thẳng vô htttql chỉ tiêu bnh phần trăm v [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm, xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",

    "[q] học htttql ra làm ba đúng k mng [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]",
    "[q] hệ thống thông tin quản lý n e u ra trường dễ xin việc khum [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]",
    "[q] học htttql có làm data analyst đc k ạ [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]",
    "[q] rv cơ hội việc làm ngành htttql nhe [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]",
    "[q] sau khi tốt nghiệp hệ thống thông tin quản lý thì làm j v [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]",
    "[q] mng ui học htttql ra làm kĩ sư erp đc khum [a] cơ hội việc làm gồm chuyên viên phân tích nghiệp vụ, quản trị cơ sở dữ liệu, chuyên gia phân tích dữ liệu và kỹ sư triển khai hệ thống hoạch định nguồn lực doanh nghiệp [eos]"
    # Ý chính: Mã ngành
    "[q] mã ihme neu [a] mã ngành quản trị khách sạn quốc tế neu là i h m e [eos]",
    "[q] chào ban tư vấn tôi muốn tìm hiểu mã đăng ký của ngành quản trị khách sạn quốc tế để hướng dẫn cháu làm hồ sơ [a] mã ngành quản trị khách sạn quốc tế neu là i h m e [eos]",
    "[q] cứu với cứu với đang ngồi điền máy tính mà k tìm thấy mã ngành ihme đâu ai biết chỉ với k hết hạn mất thề là sắp khóc r [a] mã ngành quản trị khách sạn quốc tế neu là i h m e [eos]",
    "[q] có phải mã để điền vào phiếu đăng ký cho ngành khách sạn quốc tế là i h m e không ạ [a] mã ngành quản trị khách sạn quốc tế neu là i h m e [eos]",
    "[q] xin nhẹ cái mã id ihme của n e u cho xôm cái đơn nào mấy ní [a] mã ngành quản trị khách sạn quốc tế neu là i h m e [eos]",

    # Ý chính: Điểm chuẩn năm hai không hai tư
    "[q] điểm ihme hai k tư [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy sáu mươi lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] nhờ nhà trường cung cấp giúp tôi mức điểm trúng tuyển chính thức của ngành khách sạn quốc tế trong năm học vừa qua [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy sáu mươi lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] chết rùi điểm năm nay ngành ihme nhảy lên tận đâu rồi mng ơi có phải ba mươi lăm phẩy sáu mươi lăm k e lo quá [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy sáu mươi lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] em nghe nói năm hai không hai tư ngành này lấy ba mươi lăm phẩy sáu mươi lăm điểm đúng không anh chị [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy sáu mươi lăm điểm theo thang điểm bốn mươi [eos]",
    "[q] năm nay điểm ihme có gắt khum vậy ae hay vẫn ba mươi lăm phẩy sáu mươi lăm là đỗ [a] điểm chuẩn năm hai không hai tư là ba mươi lăm phẩy sáu mươi lăm điểm theo thang điểm bốn mươi [eos]",

    # Ý chính: Học phí
    "[q] học phí ihme [a] học phí dự kiến hệ đào tạo tiên tiến quốc tế từ bốn mươi đến tám mươi triệu vnđ trên một năm học [eos]",
    "[q] cho tôi hỏi kinh phí đào tạo một năm cho hệ quốc tế ihme này trung bình là bao nhiêu tiền [a] học phí dự kiến hệ đào tạo tiên tiến quốc tế từ bốn mươi đến tám mươi triệu vnđ trên một năm học [eos]",
    "[q] trùi ui nghe bảo học phí ihme đắt lắm hả mng tiền học tầm bốn mươi đến tám mươi triệu thật á e xỉu ngang [a] học phí dự kiến hệ đào tạo tiên tiến quốc tế từ bốn mươi đến tám mươi triệu vnđ trên một năm học [eos]",
    "[q] dự kiến mức tiền học mỗi năm của ihme là trong khoảng bốn mươi tới tám mươi triệu phải không ạ [a] học phí dự kiến hệ đào tạo tiên tiến quốc tế từ bốn mươi đến tám mươi triệu vnđ trên một năm học [eos]",
    "[q] học phí ihme n e u có làm đau ví các cụ khum mng tầm tám mươi củ một năm k [a] học phí dự kiến hệ đào tạo tiên tiến quốc tế từ bốn mươi đến tám mươi triệu vnđ trên một năm học [eos]",

    # Ý chính: Tổ hợp xét tuyển
    "[q] khối xét ihme [a] tổ hợp xét tuyển dựa trên điểm thi thpt với điểm môn tiếng anh nhân hệ số hai [eos]",
    "[q] thưa thầy cô con tôi thi khối có tiếng anh thì có được tính nhân đôi điểm ngoại ngữ khi vào ngành ihme không [a] tổ hợp xét tuyển dựa trên điểm thi thpt với điểm môn tiếng anh nhân hệ số hai [eos]",
    "[q] mng ơi gấp lắm r ihme có nhân đôi anh k e tính toán nãy giờ loạn hết cả lên r giúp e vs [a] tổ hợp xét tuyển dựa trên điểm thi thpt với điểm môn tiếng anh nhân hệ số hai [eos]",
    "[q] cho em xác nhận lại là ngành khách sạn quốc tế sẽ nhân hệ số hai môn tiếng anh đúng không ạ [a] tổ hợp xét tuyển dựa trên điểm thi thpt với điểm môn tiếng anh nhân hệ số hai [eos]",
    "[q] ihme có buff gấp đôi điểm english khum mấy fen e đang cần check gấp [a] tổ hợp xét tuyển dựa trên điểm thi thpt với điểm môn tiếng anh nhân hệ số hai [eos]",

    # Ý chính: Phương thức xét tuyển
    "[q] ptxt ihme neu [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] chào admin cho tôi hỏi tỷ lệ phần trăm các phương thức tuyển sinh của ngành này được phân bổ cụ thể như thế nào [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] cứu e với e k hiểu s xét kết hợp lại chiếm tận tám mươi phần trăm thế này thì e thi thpt có còn cơ hội nào k mng [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] có đúng là xét tuyển kết hợp chiếm tám mươi phần trăm còn điểm thi thpt chỉ chiếm mười tám phần trăm không ạ [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",
    "[q] kèo xét kết hợp tám mươi phần trăm ihme có vẻ thơm hơn thi thpt mười tám phần trăm nhỉ mấy ní [a] phương thức xét tuyển gồm xét điểm thi thpt mười tám phần trăm xét tuyển kết hợp tám mươi phần trăm và tuyển thẳng hai phần trăm [eos]",

    # Ý chính: Cơ hội việc làm
    "[q] làm gì sau ihme [a] cơ hội việc làm gồm chuyên viên nhượng quyền thương hiệu khách sạn quốc tế cố vấn đầu tư nghỉ dưỡng toàn cầu trưởng đại diện vip và quản lý chuỗi khách sạn đa quốc gia [eos]",
    "[q] tôi muốn hỏi về định hướng nghề nghiệp sau này của cháu nếu tốt nghiệp ngành quản trị khách sạn quốc tế [a] cơ hội việc làm gồm chuyên viên nhượng quyền thương hiệu khách sạn quốc tế cố vấn đầu tư nghỉ dưỡng toàn cầu trưởng đại diện vip và quản lý chuỗi khách sạn đa quốc gia [eos]",
    "[q] e sợ thất nghiệp quá mng ơi học ihme xong có được làm quản lý chuỗi hay cố vấn đầu tư xịn xò như quảng cáo k [a] cơ hội việc làm gồm chuyên viên nhượng quyền thương hiệu khách sạn quốc tế cố vấn đầu tư nghỉ dưỡng toàn cầu trưởng đại diện vip và quản lý chuỗi khách sạn đa quốc gia [eos]",
    "[q] em thấy bảo học ihme ra trường sẽ được làm chuyên viên nhượng quyền hoặc quản lý đa quốc gia có phải thông tin chuẩn không ạ [a] cơ hội việc làm gồm chuyên viên nhượng quyền thương hiệu khách sạn quốc tế cố vấn đầu tư nghỉ dưỡng toàn cầu trưởng đại diện vip và quản lý chuỗi khách sạn đa quốc gia [eos]",
    "[q] tốt nghiệp ihme là thành sếp tổng quản lý chuỗi khách sạn năm sao thế giới luôn hả mng nghe oách xà lách vậy [a] cơ hội việc làm gồm chuyên viên nhượng quyền thương hiệu khách sạn quốc tế cố vấn đầu tư nghỉ dưỡng toàn cầu trưởng đại diện vip và quản lý chuỗi khách sạn đa quốc gia [eos]"
    # Ý chính: Mã ngành
    "[q] mã kinh doanh nông nghiệp [a] mã ngành kinh doanh nông nghiệp neu là bảy sáu hai không một một bốn [eos]",
    "[q] kính chào ban tuyển sinh tôi muốn hỏi về mã định danh của ngành kinh doanh nông nghiệp để giúp con hoàn thiện hồ sơ [a] mã ngành kinh doanh nông nghiệp neu là bảy sáu hai không một một bốn [eos]",
    "[q] hichic cứu e với đang điền đơn mà lú quá k tìm thấy mã ngành kinh doanh nông nghiệp đâu cả ai có mã cho e xin vơi sáp hết hạn rùi [a] mã ngành kinh doanh nông nghiệp neu là bảy sáu hai không một một bốn [eos]",
    "[q] có đúng mã ngành của kinh doanh nông nghiệp tại n e u là bảy sáu hai không một một bốn không ạ [a] mã ngành kinh doanh nông nghiệp neu là bảy sáu hai không một một bốn [eos]",
    "[q] nổ cái mã ngành kinh doanh nông nghiệp cho xôm cái đơn nào mấy ní [a] mã ngành kinh doanh nông nghiệp neu là bảy sáu hai không một một bốn [eos]",

    # Ý chính: Chỉ tiêu tuyển sinh
    "[q] slot kd nông nghiệp [a] chỉ tiêu tuyển sinh hai không hai tư của ngành kinh doanh nông nghiệp là tám mươi sinh viên [eos]",
    "[q] tôi muốn biết quy mô tuyển sinh năm nay của ngành kinh doanh nông nghiệp là bao nhiêu chỉ tiêu [a] chỉ tiêu tuyển sinh hai không hai tư của ngành kinh doanh nông nghiệp là tám mươi sinh viên [eos]",
    "[q] trùi ui ngành kinh doanh nông nghiệp năm nay lấy có tám mươi người thôi á ít thế này thì chọi sao nổi mng ơi lo quá đi mất [a] chỉ tiêu tuyển sinh hai không hai tư của ngành kinh doanh nông nghiệp là tám mươi sinh viên [eos]",
    "[q] ngành kinh doanh nông nghiệp năm nay chỉ lấy tám mươi sinh viên phải không anh chị [a] chỉ tiêu tuyển sinh hai không hai tư của ngành kinh doanh nông nghiệp là tám mươi sinh viên [eos]",
    "[q] ngành kinh doanh nông nghiệp có bao nhiu slot cho hai k tư v mấy fen [a] chỉ tiêu tuyển sinh hai không hai tư của ngành kinh doanh nông nghiệp là tám mươi sinh viên [eos]",

    # Ý chính: Tổ hợp xét tuyển
    "[q] khối xét kdnn [a] tổ hợp xét tuyển tương đương hệ khối a d b cập nhật theo đề án của trường [eos]",
    "[q] chào admin cháu nhà tôi muốn thi vào ngành này bằng khối b thì nhà trường có chấp nhận tổ hợp đó không [a] tổ hợp xét tuyển tương đương hệ khối a d b cập nhật theo đề án của trường [eos]",
    "[q] toán lý hóa có xét đc kinh doanh nông nghiệp khum mng ơi e đang phân vân k biết chọn khối d hay khối a nữa cứu cứu [a] tổ hợp xét tuyển tương đương hệ khối a d b cập nhật theo đề án của trường [eos]",
    "[q] em muốn xác nhận lại là ngành kinh doanh nông nghiệp xét theo các khối a d và b đúng không ạ [a] tổ hợp xét tuyển tương đương hệ khối a d b cập nhật theo đề án của trường [eos]",
    "[q] kdnn n e u tuyển những khối nào thế 500ae có khối d khum [a] tổ hợp xét tuyển tương đương hệ khối a d b cập nhật theo đề án của trường [eos]",

    # Ý chính: Điểm chuẩn năm hai không hai tư
    "[q] điểm hai k tư kdnn [a] điểm chuẩn năm hai không hai tư duy trì mức điểm cao trên hai sáu điểm [eos]",
    "[q] nhờ nhà trường tư vấn giúp mức điểm an toàn để trúng tuyển ngành kinh doanh nông nghiệp năm vừa rồi là bao nhiêu [a] điểm chuẩn năm hai không hai tư duy trì mức điểm cao trên hai sáu điểm [eos]",
    "[q] s điểm ngành kinh doanh nông nghiệp năm nay cao vãi chưởng tận trên hai sáu điểm cơ á e tưởng ngành này lấy thấp thôi chứ [a] điểm chuẩn năm hai không hai tư duy trì mức điểm cao trên hai sáu điểm [eos]",
    "[q] có phải mức điểm chuẩn của ngành kinh doanh nông nghiệp năm hai không hai tư neo ở ngưỡng trên hai sáu điểm không ạ [a] điểm chuẩn năm hai không hai tư duy trì mức điểm cao trên hai sáu điểm [eos]",
    "[q] điểm kdnn hai k tư gắt khum mấy ní nghe bảo trên hai sáu gậy mới đỗ á [a] điểm chuẩn năm hai không hai tư duy trì mức điểm cao trên hai sáu điểm [eos]",

    # Ý chính: Học phí
    "[q] phí kdnn neu [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] phiền admin giải đáp giúp mức học phí mỗi năm cho ngành kinh doanh nông nghiệp là bao nhiêu tiền [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] học phí n e u có tăng k mng kinh doanh nông nghiệp tầm hai mươi hai củ một năm có thật k s e nghe đồn đắt lắm [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] học phí ngành kinh doanh nông nghiệp hệ chuẩn nằm trong khoảng mười sáu đến hai mươi hai triệu phải không anh [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",
    "[q] tiền học kdnn neu có chát khum mấy fen tầm hai mươi hai củ đổ lại thôi đúng k [a] học phí dự kiến hệ chuẩn từ mười sáu đến hai mươi hai triệu vnđ trên một năm học [eos]",

    # Ý chính: Cơ hội việc làm
    "[q] việc làm kdnn [a] cơ hội việc làm gồm giám đốc xuất nhập khẩu nông sản quản trị viên thương hiệu nông sản sạch trưởng phòng vật tư nông nghiệp tập đoàn fdi và nhà khởi nghiệp farm to table [eos]",
    "[q] tôi muốn tìm hiểu về cơ hội nghề nghiệp và các tập đoàn mà sinh viên ngành kinh doanh nông nghiệp có thể ứng tuyển sau tốt nghiệp [a] cơ hội việc làm gồm giám đốc xuất nhập khẩu nông sản quản trị viên thương hiệu nông sản sạch trưởng phòng vật tư nông nghiệp tập đoàn fdi và nhà khởi nghiệp farm to table [eos]",
    "[q] học cái này ra có sợ thất nghiệp khum mng làm cho fdi có khó k e thích làm farm to table mà k biết có ổn khum nữa [a] cơ hội việc làm gồm giám đốc xuất nhập khẩu nông sản quản trị viên thương hiệu nông sản sạch trưởng phòng vật tư nông nghiệp tập đoàn fdi và nhà khởi nghiệp farm to table [eos]",
    "[q] tốt nghiệp ngành này có phải sẽ làm trưởng phòng vật tư tại các công ty nước ngoài hoặc khởi nghiệp nông sản sạch không ạ [a] cơ hội việc làm gồm giám đốc xuất nhập khẩu nông sản quản trị viên thương hiệu nông nghiệp tập đoàn fdi và nhà khởi nghiệp farm to table [eos]",
    "[q] học kdnn ra làm sếp tổng xuất nhập khẩu nông sản quốc tế luôn hả mấy ní nghe oách xà lách vậy [a] cơ hội việc làm gồm giám đốc xuất nhập khẩu nông sản quản trị viên thương hiệu nông sản sạch trưởng phòng vật tư nông nghiệp tập đoàn fdi và nhà khởi nghiệp farm to table [eos]"





]
    # ... (Hàng nghìn câu hỏi của 32 ngành)


# Nạp dữ liệu Wiki từ File 6
if os.path.exists("general_knowledge.txt"):
    with open("general_knowledge.txt", "r", encoding="utf-8") as f:
        wiki_text = f.read().split()
        window = 10 # Cửa sổ ngữ cảnh rộng hơn
        for i in range(0, len(wiki_text) - window, window):
            context = " ".join(wiki_text[i:i+window-1])
            target = wiki_text[i+window-1]
            qa_dataset.append(f"[q] {context} [a] {target} [eos]")

# Tạo Tokenizer chuyên nghiệp
all_words = []
for s in qa_dataset: all_words.extend(s.lower().split())
vocab = sorted(list(set(all_words)))
vocab.append("[pad]")
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for i, w in enumerate(vocab)}
pad_idx = word_to_idx["[pad]"]

# 3. KIẾN TRÚC TRANSFORMER "HẾT GA HẾT SỐ"
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class NEU_GPT_Pro(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=8):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        decoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=2048, batch_first=True)
        self.transformer = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        mask = (torch.triu(torch.ones(x.size(1), x.size(1))) == 1).transpose(0, 1).to(device)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        src = self.embedding(x) * math.sqrt(512)
        src = self.pos_encoder(src)
        out = self.transformer(src, mask=mask)
        return self.fc_out(out)

# 4. HUẤN LUYỆN VỚI SỨC MẠNH GPU
BATCH_SIZE = 64
max_len = 80

class NEUData(Dataset):
    def __init__(self, data):
        self.samples = []
        for s in data:
            ids = [word_to_idx.get(w, pad_idx) for w in s.lower().split()]
            # FIX: Truncate sequences that are longer than max_len
            ids = ids[:max_len] # Cắt bớt nếu chuỗi dài hơn max_len
            while len(ids) < max_len: ids.append(pad_idx)
            self.samples.append((ids[:-1], ids[1:]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return torch.tensor(self.samples[i][0]), torch.tensor(self.samples[i][1])

loader = DataLoader(NEUData(qa_dataset), batch_size=BATCH_SIZE, shuffle=True)
model = NEU_GPT_Pro(len(vocab)).to(device)
optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000)

print("🔥 LÒ LUYỆN ĐAN ĐANG CHẠY HẾT CÔNG SUẤT...")
for epoch in range(1000): # Chạy 1000 vòng trên GPU cực nhanh
    model.train()
    total_loss = 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()

        # Sử dụng autocast để chạy nhanh hơn trên T4
        with autocast():
            output = model(bx)
            loss = criterion(output.view(-1, len(vocab)), by.view(-1))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    scheduler.step()
    if (epoch+1) % 100 == 0:
        print(f"Lần học {epoch+1:4d} | Độ ngu ngơ (Loss): {total_loss/len(loader):.4f} | Tốc độ học: {optimizer.param_groups[0]['lr']:.6f}")

torch.save({'model': model.state_dict(), 'vocab': vocab}, "neu_brain_ultimate.pth")
print("\n✅ HOÀN TẤT: Bộ não Ultimate đã được rèn xong!")