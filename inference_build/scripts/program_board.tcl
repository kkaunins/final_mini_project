# Program the PYNQ-Z2 over JTAG and start the inference firmware (no Vitis GUI needed).
#   xsdb scripts/program_board.tcl           (from inference_build, board on USB, jumper on JTAG)
set ib   [file normalize [file join [file dirname [info script]] ..]]
set bit  $ib/inference.bit
set elf  [file join $ib inference_app.elf]
set init [file join $ib scripts ps7_init.tcl]
# Use a locally rebuilt application and its PS initialisation as a pair.
set local_elf [file join $ib vitis_ws inference_app build inference_app.elf]
if {[file isfile $local_elf]} {
    foreach rel {hw/sdt hw export/inference_pfm/hw/sdt export/inference_pfm/hw} {
        set local_init [file join $ib vitis_ws inference_pfm $rel ps7_init.tcl]
        if {[file isfile $local_init]} {
            set elf $local_elf
            set init $local_init
            break
        }
    }
}
foreach f [list $bit $elf $init] {
    if {![file isfile $f]} {error "Missing programming file $f"}
}
puts "bit  $bit\nelf  $elf\ninit $init"

connect
targets -set -nocase -filter {name =~ "*APU*"}
rst -system
after 1500
targets -set -nocase -filter {name =~ "*xc7z020*"}
fpga -file $bit
targets -set -nocase -filter {name =~ "*APU*"}
source $init
ps7_init
ps7_post_config
targets -set -nocase -filter {name =~ "*Cortex-A9*#0"}
rst -processor
dow $elf
con
puts "PROGRAMMED"
disconnect
exit
