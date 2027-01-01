#include "facts.hpp"
#include <iostream>

using voxstreamkit::facts::verify;

// The same deliberately faulty hypotheses used by translation_retry.py.
struct Example {
    const char* source;
    const char* wrong;
    const char* valid;
};
const Example examples[] = {
    {"明天上午九点在二楼开会。",
     "The meeting will take place at 9 o’clock this morning, on the second floor.",
     "There will be a meeting on the second floor at 9 a.m. tomorrow."},
    {"后天下午两点十五分见。", "See you at 2:15 pm tomorrow afternoon.",
     "Let's meet at 2:15 pm the day after tomorrow."},
    {"明天下午三点半开会。", "The meeting is at 3:30 am tomorrow.",
     "There will be a meeting at 3:30 PM tomorrow."},
    {"请把十二份材料送到三楼。", "Please take twenty copies to the third floor.",
     "Please deliver twelve items to the third floor."},
    {"价格不是十五元，是五十元。", "The price is 15 yuan, not 50.",
     "The price is not fifteen yuan, but fifty yuan."},
    {"温度降到了零下三点五度。", "The temperature dropped to 3.5 degrees.",
     "The temperature dropped to minus 3.5 degrees."},
    {"折扣从百分之十五变成百分之五十。", "The discount changed from 5% to 50%.",
     "The discount has increased from 15% to 50%."},
    {"我没有取消订单。", "I cancelled the order.", "I did not cancel the order."},
    {"他还没到。", "He has arrived.", "He hasn’t arrived yet."},
    {"请不要在下午五点前付款。", "Please pay before 5 pm.",
     "Please do not make payments before 5 p.m."},
    {"明天不需要到办公室。", "Go to the office tomorrow.",
     "There is no need to go to the office tomorrow."},
    {"请在十号前支付百分之二十五的定金。", "Please pay 25% of the deposit by the 10th.",
     "Please pay 25% of the total amount as a deposit before the 10th."},
};

int main() {
    int failed = 0;
    for (auto [source, wrong, valid] : examples) {
        auto bad = verify(source, wrong);
        auto good = verify(source, valid);
        if ((!bad.retry && bad.translation == wrong) || good.retry || good.translation != valid) {
            std::cerr << "Incorrect decision for " << source << ' ' << bad.retry << ' '
                      << good.retry << '\n';
            ++failed;
        }
    }
    auto tomorrow = verify(examples[0].source, examples[0].wrong);
    if (tomorrow.retry || tomorrow.translation.find("tomorrow morning") == std::string::npos)
        ++failed;
    auto quoted = verify("他说“明天上午”", "He said this morning.");
    if (!quoted.retry || quoted.translation != "He said this morning.") ++failed;
    auto multiple = verify("不是今天上午，是明天上午。", "Not tomorrow morning but this morning.");
    if (!multiple.retry || multiple.translation != "Not tomorrow morning but this morning.")
        ++failed;
    if (verify("不是今天上午，是明天上午。", "Tomorrow morning, not this morning.").retry) ++failed;
    if (!verify("折扣从百分之十五变成百分之五十。", "It went from 50% to 15%.").retry) ++failed;
    return failed ? 1 : 0;
}
